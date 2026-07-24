import json
import logging
import os
import sys

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s", force=True)
logging.captureWarnings(True)
logging.getLogger("qwen_omni_utils.v2_5.vision_process").setLevel(logging.INFO)

import tqdm
import torch
from moviepy import VideoFileClip
REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "qwen-omni-utils", "src"))
from collections import defaultdict
from typing import Dict, List

from transformers import Qwen2_5OmniProcessor
import argparse
import datetime
import time

parser = argparse.ArgumentParser()
parser.add_argument('--OMNIPRUNE_KEEP_RATIO', type=float, default=0.4, help='Global keep ratio alpha for Omni-Prune')
parser.add_argument('--num-gpus', type=int, default=4, help='Number of GPUs to use for evaluation')
parser.add_argument('--model_path', type=str, default="/path/to/Qwen2.5-Omni-7B", help='Model path')
args, _ = parser.parse_known_args()
KEEP_RATIO = args.OMNIPRUNE_KEEP_RATIO
NUM_GPUS = args.num_gpus
MODEL_PATH = args.model_path

from omniprune.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
from qwen_omni_utils import process_mm_info

DATA_PATH = "/path/to/WorldSense/worldsense_qa.json"
VIDEO_DIR = "/path/to/WorldSense"


def _build_output_dir() -> str:
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_prefix = f"{current_time}_omniprune"
    output_dir = os.path.join("logs/results_worldsense", log_prefix)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def _load_model_and_processor(device_id: int):
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map=f"cuda:{device_id}",
        attn_implementation="flash_attention_2",
    )

    model.thinker.keep_ratio = None if KEEP_RATIO < 0 else KEEP_RATIO

    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    return model, processor

# Load benchmark data
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    qa_data = json.load(f)

# Reformat json into a flat list of samples (for all tasks)
benchmark_data = []
for vid, v in qa_data.items():
    for key in v:
        if key.startswith("task"):
            task_obj = v[key]
            sample = {
                "video": v["video_id"] + ".mp4",
                "video_id": v["video_id"],
                "video_caption": v.get("video_caption", ""),
                "problem_type": task_obj.get("task_type", key),
                "data_type": task_obj.get("task_domain", ""),
                "domain": v.get("domain", ""),
                "question": task_obj["question"],
                "answer": task_obj["answer"],
                "candidates": task_obj["candidates"]
            }
            benchmark_data.append(sample)


def _check_if_video_has_audio(video_path):
    try:
        clip = VideoFileClip(video_path)
        return clip.audio is not None
    except Exception as e:
        return False

def evaluate_sample(sample: Dict, model, processor) -> Dict:
    """Evaluate a single sample and return the result"""
    video_path = os.path.join(VIDEO_DIR, sample["video"])
    question = sample["question"]
    candidates = sample["candidates"]
    correct_answer = sample["answer"]
    
    # Format candidates as text
    candidates_text = "\n".join(candidates)
    prompt = f"{question}\nOptions:\n{candidates_text}\nAnswer with the option's letter from the given choices directly."
    print(prompt)
    conversation = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech. Please analyze the video carefully and select the most appropriate answer from the given options."}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    
    try:

        # Disable extra metric profiling for now. It adds large overhead and
        # slows down the evaluation loop substantially.
        do_metrics = False

        USE_AUDIO_IN_VIDEO = _check_if_video_has_audio(video_path)
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos, video_kwargs = process_mm_info(
            conversation,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            return_video_kwargs=True,
        )
        num_input_frames = videos[0].shape[0]
        model.thinker.nframes = num_input_frames
        inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
        inputs = inputs.to(model.device).to(model.dtype)
        tflops = None
        latency_sec = None
        cont = model.generate(
            **inputs,
            return_audio=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
            do_sample=True,
            temperature=1,
            top_p=None,
            num_beams=1,
            max_new_tokens=100,
            use_cache=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            thinker_do_sample=False,
        )

        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
        answers = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        peak_mem_bytes = None


        predicted_answer = None
        resp_text = answers[0].strip() if answers and answers[0] else ""
        for opt in ["A", "B", "C", "D", "E", "F"]:
            if resp_text.upper().strip().startswith(opt):
                predicted_answer = opt
                break
        if predicted_answer is None and len(resp_text) > 0:
            predicted_answer = resp_text[0].upper()
        is_correct = (predicted_answer == correct_answer)

        result = {
            "latency_sec": latency_sec,
            "peak_mem_bytes": peak_mem_bytes,
            "tflops": tflops,
            "video": sample["video"],
            "video_id": sample.get("video_id", ""),
            "question": question,
            "candidates": candidates,
            "video_caption": sample.get("video_caption", ""),
            "correct_answer": correct_answer,
            "predicted_answer": predicted_answer,
            "is_correct": is_correct,
            "problem_type": sample["problem_type"],
            "data_type": sample["data_type"],
            "domain": sample["domain"],
            "model_response": resp_text
        }
        
        return result
        
    except Exception as e:
        return {
            "latency_sec": None,
            "peak_mem_bytes": None,
            "tflops": None,
            "video": sample["video"],
            "video_id": sample.get("video_id", ""),
            "question": question,
            "candidates": candidates,
            "video_caption": sample.get("video_caption", ""),
            "correct_answer": correct_answer,
            "predicted_answer": None,
            "is_correct": False,
            "problem_type": sample["problem_type"],
            "data_type": sample["data_type"],
            "domain": sample.get("domain", ""),
            "model_response": f"Error: {str(e)}"
        }

def calculate_accuracy(results: List[Dict]) -> Dict:
    total_samples = len(results)
    correct_predictions = sum(1 for r in results if r["is_correct"])
    overall_accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    
    domain_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in results:
        domain = result.get("domain", "")
        domain_stats[domain]["total"] += 1
        if result["is_correct"]:
            domain_stats[domain]["correct"] += 1

    domain_accuracy = {}
    for domain, stats in domain_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        domain_accuracy[domain] = {
            "accuracy": accuracy,
            "correct": stats["correct"],
            "total": stats["total"]
        }

    problem_type_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in results:
        problem_type = result["problem_type"]
        problem_type_stats[problem_type]["total"] += 1
        if result["is_correct"]:
            problem_type_stats[problem_type]["correct"] += 1
    problem_type_accuracy = {}
    for problem_type, stats in problem_type_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        problem_type_accuracy[problem_type] = {
            "accuracy": accuracy,
            "correct": stats["correct"],
            "total": stats["total"]
        }

    latencies = [r.get("latency_sec") for r in results if r.get("latency_sec") is not None]
    avg_latency = sum(latencies) / len(latencies) if latencies else None
    peak_mems = [r.get("peak_mem_bytes") for r in results if r.get("peak_mem_bytes") is not None]
    peak_mem_bytes = max(peak_mems) if peak_mems else None
    tflops_list = [r.get("tflops") for r in results if r.get("tflops") is not None]
    avg_tflops = sum(tflops_list) / len(tflops_list) if tflops_list else None

    return {
        "overall_accuracy": overall_accuracy,
        "total_correct": correct_predictions,
        "total_samples": total_samples,
        "domain_accuracy": domain_accuracy,
        "problem_type_accuracy": problem_type_accuracy,
        "avg_latency_sec": avg_latency,
        "peak_mem_bytes": peak_mem_bytes,
        "avg_tflops": avg_tflops,
    }

def _split_data(data: List[Dict], num_parts: int) -> List[List[Dict]]:
    parts = [[] for _ in range(num_parts)]
    for idx, item in enumerate(data):
        parts[idx % num_parts].append(item)
    return parts


def _worker(rank: int, data_subset: List[Dict], output_dir: str):
    model, processor = _load_model_and_processor(rank)
    results = []
    for sample in tqdm.tqdm(data_subset, desc=f"GPU{rank}"):
        results.append(evaluate_sample(sample, model, processor))
    out_path = os.path.join(output_dir, f"evaluation_results_rank{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    test_loop_range = benchmark_data
    output_dir = _build_output_dir()

    if NUM_GPUS <= 1:
        model, processor = _load_model_and_processor(0)
        results = []
        for i, sample in enumerate(tqdm.tqdm(test_loop_range, desc="GPU0")):
            result = evaluate_sample(sample, model, processor)
            results.append(result)
    else:
        data_parts = _split_data(test_loop_range, NUM_GPUS)
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = []
        for rank in range(NUM_GPUS):
            p = ctx.Process(target=_worker, args=(rank, data_parts[rank], output_dir))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()

        results = []
        for rank in range(NUM_GPUS):
            part_path = os.path.join(output_dir, f"evaluation_results_rank{rank}.json")
            if os.path.exists(part_path):
                with open(part_path, "r", encoding="utf-8") as f:
                    results.extend(json.load(f))

    results_file = os.path.join(output_dir, "evaluation_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Calculate and save accuracy metrics
    accuracy_metrics = calculate_accuracy(results)
    print(f"Overall Accuracy: {accuracy_metrics['overall_accuracy']:.4f} "
          f"({accuracy_metrics['total_correct']}/{accuracy_metrics['total_samples']})")
    metrics_file = os.path.join(output_dir, "accuracy_metrics.json")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(accuracy_metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
