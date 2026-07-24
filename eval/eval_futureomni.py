import os
import json
import argparse
import datetime
import logging
import sys
from collections import defaultdict
from typing import Dict, List

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s", force=True)
logging.captureWarnings(True)
logging.getLogger("qwen_omni_utils.v2_5.vision_process").setLevel(logging.INFO)

import tqdm

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "qwen-omni-utils", "src"))

from transformers import Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

DATA_PATH = "/path/to/FutureOmni/futureomni_test.json"
VIDEO_ROOT = "/path/to/FutureOmni/test_videos"
MAX_VIDEO_FRAMES = 60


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


def _load_dataset(data_path: str, video_root: str) -> List[Dict]:
    if data_path.endswith(".jsonl"):
        rows = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

    samples = []
    for row in rows:
        video_rel = f"{row.get('qid', '')}.mp4"
        video_path = video_rel
        if video_root and not os.path.isabs(video_rel):
            video_path = os.path.join(video_root, video_rel)

        options = row.get("options") or []
        if not isinstance(options, list):
            try:
                options = list(options)
            except Exception:
                options = [str(options)]

        sample = {
            "video": video_path,
            "video_rel": video_rel,
            "qid": row.get("qid", ""),
            "question": row.get("question", ""),
            "options": options,
            "correct_option": row.get("answer", ""),
            "video_domain": row.get("video_domain", ""),
            "audio_type": row.get("audio_type", ""),
            "forecasting_pattern": row.get("forecasting_pattern", ""),
            "seconds": row.get("seconds", ""),
        }
        samples.append(sample)
    return samples


def _extract_option_letter(text: str):
    if not text:
        return None
    raw = text.strip().upper()
    for opt in ["A", "B", "C", "D", "E", "F", "G", "H"]:
        if raw.startswith(opt):
            return opt
    return raw[0] if raw else None


def _build_conversation(video_path: str, question: str, options: List[str]):
    options_text = "\n".join(options)
    prompt = (
        "You are given a video. Based on the content of the video, answer the following question:\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{options_text}\n\n"
        "Answer with the option's letter directly (e.g., A, B, C, or D)."
    )
    conversation = [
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
    return conversation


def evaluate_sample(sample: Dict, model, processor, max_video_frames: int) -> Dict:
    video_path = sample["video"]
    question = sample["question"]
    options = sample["options"]
    correct_option = sample.get("correct_option", "")

    conversation = _build_conversation(video_path, question, options)

    try:
        use_audio_in_video = True
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos, video_kwargs = process_mm_info(
            conversation,
            use_audio_in_video=use_audio_in_video,
            return_video_kwargs=True,
        )
        if videos is not None and len(videos) > 0:
            v0 = videos[0]
            try:
                total_frames = v0.shape[0]
                if max_video_frames > 0 and total_frames > max_video_frames:
                    step = total_frames / max_video_frames
                    idx = [int(i * step) for i in range(max_video_frames)]
                    if isinstance(v0, list):
                        v0 = [v0[i] for i in idx]
                    else:
                        v0 = v0[idx]
                    videos[0] = v0
            except Exception:
                pass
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
            max_new_tokens=128,
            use_cache=True,
            use_audio_in_video=use_audio_in_video,
            thinker_do_sample=False,
        )
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
        answers = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        resp_text = answers[0].strip() if answers and answers[0] else ""
        predicted_option = _extract_option_letter(resp_text)
        is_correct = predicted_option == correct_option

        return {
            "video": sample.get("video_rel", ""),
            "qid": sample.get("qid", ""),
            "question": question,
            "options": options,
            "correct_option": correct_option,
            "predicted_option": predicted_option,
            "is_correct": is_correct,
            "video_domain": sample.get("video_domain", ""),
            "audio_type": sample.get("audio_type", ""),
            "forecasting_pattern": sample.get("forecasting_pattern", ""),
            "seconds": sample.get("seconds", ""),
            "model_response": resp_text,
        }

    except Exception as e:
        return {
            "video": sample.get("video_rel", ""),
            "qid": sample.get("qid", ""),
            "question": question,
            "options": options,
            "correct_option": correct_option,
            "predicted_option": None,
            "is_correct": False,
            "video_domain": sample.get("video_domain", ""),
            "audio_type": sample.get("audio_type", ""),
            "forecasting_pattern": sample.get("forecasting_pattern", ""),
            "seconds": sample.get("seconds", ""),
            "model_response": f"Error: {str(e)}",
        }


def calculate_accuracy(results: List[Dict]) -> Dict:
    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct"))
    overall = correct / total if total > 0 else 0

    def _acc_by(key: str):
        stats = defaultdict(lambda: {"correct": 0, "total": 0})
        for r in results:
            k = r.get(key, "")
            stats[k]["total"] += 1
            if r.get("is_correct"):
                stats[k]["correct"] += 1
        return {k: {"accuracy": (v["correct"] / v["total"] if v["total"] else 0), **v} for k, v in stats.items()}

    return {
        "overall_accuracy": overall,
        "total_correct": correct,
        "total_samples": total,
        "video_domain_accuracy": _acc_by("video_domain"),
        "audio_type_accuracy": _acc_by("audio_type"),
        "forecasting_pattern_accuracy": _acc_by("forecasting_pattern"),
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
    max_video_frames: int,
):
    model, processor = _load_model_and_processor(rank, model_path, keep_ratio)
    results = []
    for sample in tqdm.tqdm(data_subset, desc=f"GPU{rank}"):
        results.append(evaluate_sample(sample, model, processor, max_video_frames))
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
    output_dir = os.path.join("logs/results_futureomni", log_prefix)
    os.makedirs(output_dir, exist_ok=True)

    data = _load_dataset(DATA_PATH, VIDEO_ROOT)

    if args.num_gpus <= 1:
        model, processor = _load_model_and_processor(0, args.model_path, keep_ratio)
        results = []
        for i, sample in enumerate(tqdm.tqdm(data, desc="GPU0")):
            results.append(evaluate_sample(sample, model, processor, MAX_VIDEO_FRAMES))
    else:
        parts = _split_data(data, args.num_gpus)
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = []
        for rank in range(args.num_gpus):
            p = ctx.Process(
                target=_worker,
                args=(rank, parts[rank], output_dir, args.model_path, keep_ratio, MAX_VIDEO_FRAMES),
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
