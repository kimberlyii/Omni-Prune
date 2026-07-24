import argparse
import datetime
import json
import logging
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s", force=True)
logging.captureWarnings(True)
logging.getLogger("qwen_omni_utils.v2_5.vision_process").setLevel(logging.INFO)

import pyarrow as pa
import pyarrow.ipc as ipc
import tqdm
from moviepy import VideoFileClip
from transformers import Qwen2_5OmniProcessor

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "qwen-omni-utils", "src"))

from qwen_omni_utils import process_mm_info

DATA_PATH = "/path/to/lmms-lab___video-mme/videomme/0.0.0/ead1408f75b618502df9a1d8e0950166bf0a2a0b/video-mme-test.arrow"
VIDEO_ROOT = "/path/to/videomme/data"


def _select_model_class():
    from omniprune.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
    return Qwen2_5OmniForConditionalGeneration


def _load_model_and_processor(device_id: int, model_path: str, keep_ratio):
    model_cls = _select_model_class()
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=f"cuda:{device_id}",
        attn_implementation="flash_attention_2",
    )
    if hasattr(model, "thinker"):
        model.thinker.keep_ratio = keep_ratio

    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    return model, processor


def _read_arrow_rows(data_path: str) -> List[Dict]:
    with pa.memory_map(data_path, "r") as source:
        reader = ipc.open_stream(source)
        table = reader.read_all()
    return table.to_pylist()


def _resolve_video_path(video_root: str, video_id: str) -> Optional[str]:
    candidates = [
        os.path.join(video_root, f"{video_id}.mp4"),
        os.path.join(video_root, f"{video_id}.MP4"),
        os.path.join(video_root, f"{video_id}.mkv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _load_dataset(data_path: str, video_root: str) -> List[Dict]:
    rows = _read_arrow_rows(data_path)
    samples: List[Dict] = []
    for row in rows:
        video_id = row.get("videoID")
        if not video_id:
            continue
        video_path = _resolve_video_path(video_root, video_id)
        if video_path is None:
            continue
        samples.append(
            {
                "video": video_path,
                "video_id": video_id,
                "question_id": row.get("question_id", ""),
                "question": row.get("question", ""),
                "options": row.get("options", []),
                "answer": row.get("answer", ""),
                "duration": row.get("duration", ""),
                "domain": row.get("domain", ""),
                "sub_category": row.get("sub_category", ""),
                "task_type": row.get("task_type", ""),
            }
        )
    return samples


def _extract_option_letter(text: str) -> Optional[str]:
    if not text:
        return None
    raw = text.strip().upper()
    for opt in ["A", "B", "C", "D"]:
        if raw.startswith(opt):
            return opt
    match = re.search(r"\b([ABCD])\b", raw)
    if match:
        return match.group(1)
    return raw[0] if raw else None


def _check_if_video_has_audio(video_path: str) -> bool:
    try:
        clip = VideoFileClip(video_path)
        has_audio = clip.audio is not None
        clip.close()
        return has_audio
    except Exception as e:
        return False


def _build_conversation(video_path: str, question: str, options: List[str]) -> List[Dict]:
    option_text = "\n".join(options)
    prompt = (
        "Select the best answer to the following multiple-choice question based on the video"
        ". Respond with only the letter (A, B, C, or D) of the correct option.\n"
        + f"{question}\n{option_text}\n\nAnswer with the option's letter from the given choices directly."
    )
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
                    ),
                }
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


def evaluate_sample(sample: Dict, model, processor) -> Dict:
    conversation = _build_conversation(sample["video"], sample["question"], sample["options"])

    try:
        use_audio_in_video = _check_if_video_has_audio(sample["video"])
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos, video_kwargs = process_mm_info(
            conversation,
            use_audio_in_video=use_audio_in_video,
            return_video_kwargs=True,
        )
        num_input_frames = videos[0].shape[0]
        if hasattr(model, "thinker"):
            model.thinker.nframes = num_input_frames

        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        )
        inputs = inputs.to(model.device).to(model.dtype)

        cont = model.generate(
            **inputs,
            return_audio=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
            do_sample=True,
            temperature=1,
            top_p=None,
            num_beams=1,
            max_new_tokens=64,
            use_cache=True,
            use_audio_in_video=use_audio_in_video,
            thinker_do_sample=False,
        )
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
        answers = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        resp_text = answers[0].strip() if answers and answers[0] else ""
        predicted_answer = _extract_option_letter(resp_text)
        is_correct = predicted_answer == sample["answer"]

        result = {
            "video_id": sample["video_id"],
            "question_id": sample["question_id"],
            "question": sample["question"],
            "options": sample["options"],
            "correct_answer": sample["answer"],
            "predicted_answer": predicted_answer,
            "is_correct": is_correct,
            "duration": sample["duration"],
            "domain": sample["domain"],
            "sub_category": sample["sub_category"],
            "task_type": sample["task_type"],
            "model_response": resp_text,
        }
        return result
    except Exception as e:
        return {
            "video_id": sample["video_id"],
            "question_id": sample["question_id"],
            "question": sample["question"],
            "options": sample["options"],
            "correct_answer": sample["answer"],
            "predicted_answer": None,
            "is_correct": False,
            "duration": sample["duration"],
            "domain": sample["domain"],
            "sub_category": sample["sub_category"],
            "task_type": sample["task_type"],
            "model_response": f"Error: {str(e)}",
        }


def _acc_by(results: List[Dict], key: str) -> Dict[str, Dict[str, float]]:
    stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in results:
        bucket = result.get(key, "")
        stats[bucket]["total"] += 1
        if result.get("is_correct"):
            stats[bucket]["correct"] += 1
    return {
        bucket: {
            "accuracy": values["correct"] / values["total"] if values["total"] > 0 else 0,
            "correct": values["correct"],
            "total": values["total"],
        }
        for bucket, values in stats.items()
    }


def calculate_accuracy(results: List[Dict]) -> Dict:
    total = len(results)
    correct = sum(1 for item in results if item.get("is_correct"))
    return {
        "overall_accuracy": correct / total if total > 0 else 0,
        "total_correct": correct,
        "total_samples": total,
        "duration_accuracy": _acc_by(results, "duration"),
        "domain_accuracy": _acc_by(results, "domain"),
        "sub_category_accuracy": _acc_by(results, "sub_category"),
        "task_type_accuracy": _acc_by(results, "task_type"),
    }


def _split_data(data: List[Dict], num_parts: int) -> List[List[Dict]]:
    parts = [[] for _ in range(num_parts)]
    for idx, item in enumerate(data):
        parts[idx % num_parts].append(item)
    return parts


def _worker(
    rank: int,
    data_subset: List[Dict],
    output_dir: str,
    model_path: str,
    keep_ratio,
):
    model, processor = _load_model_and_processor(rank, model_path, keep_ratio)
    results = []
    for sample in tqdm.tqdm(data_subset, desc=f"GPU{rank}"):
        results.append(evaluate_sample(sample, model, processor))
    out_path = os.path.join(output_dir, f"evaluation_results_rank{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--OMNIPRUNE_KEEP_RATIO', type=float, default=0.4)
    parser.add_argument('--num-gpus', type=int, default=4)
    parser.add_argument('--model_path', type=str, default='/path/to/Qwen2.5-Omni-7B')
    args = parser.parse_args()

    keep_ratio = None if args.OMNIPRUNE_KEEP_RATIO < 0 else args.OMNIPRUNE_KEEP_RATIO
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_prefix = f"{current_time}_omniprune"
    output_dir = os.path.join("logs/results_videomme", log_prefix)
    os.makedirs(output_dir, exist_ok=True)

    data = _load_dataset(DATA_PATH, VIDEO_ROOT)

    if args.num_gpus <= 1:
        model, processor = _load_model_and_processor(0, args.model_path, keep_ratio)
        results = []
        for i, sample in enumerate(tqdm.tqdm(data, desc="GPU0")):
            results.append(evaluate_sample(sample, model, processor))
    else:
        parts = _split_data(data, args.num_gpus)
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        procs = []
        for rank in range(args.num_gpus):
            p = ctx.Process(
                target=_worker,
                args=(rank, parts[rank], output_dir, args.model_path, keep_ratio),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()

        results = []
        for rank in range(args.num_gpus):
            part_path = os.path.join(output_dir, f"evaluation_results_rank{rank}.json")
            if os.path.exists(part_path):
                with open(part_path, "r", encoding="utf-8") as f:
                    results.extend(json.load(f))

    results_file = os.path.join(output_dir, "evaluation_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    metrics = calculate_accuracy(results)
    print(f"Overall Accuracy: {metrics['overall_accuracy']:.4f} "
          f"({metrics['total_correct']}/{metrics['total_samples']})")
    metrics_file = os.path.join(output_dir, "accuracy_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
