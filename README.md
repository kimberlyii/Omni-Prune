<div align="center">

# Omni-Prune

### Query-Aware Unified Token Pruning for Efficient Omnimodal Large Language Models

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Backbone-Qwen2.5--Omni-7C3AED.svg)](https://github.com/QwenLM/Qwen2.5-Omni)
[![Code](https://img.shields.io/badge/Code-GitHub-181717.svg)](https://github.com/Yiming1120/Omni-Prune)

**Yiming Zhong · Chang Nie · Caifeng Shan**<br>
Nanjing University

</div>

Omni-Prune is a **training-free, query-aware token pruning framework** for
omnimodal large language models. It jointly reasons over text, audio, and video
to remove redundant tokens before LLM prefill while preserving task-relevant
cross-modal evidence.

At only **35% token retention**, Omni-Prune preserves **99.0%** of the
full-token accuracy on Qwen2.5-Omni-7B while delivering up to **3.25× faster
prefill** and reducing peak GPU memory by **6.4 GB**.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Comparison of token-pruning paradigms">
</p>

## Highlights

- **Query-aware unified pruning** — text-query relevance participates directly
  in audio-video token selection.
- **Audio-anchor adaptive windowing (AAW)** — audio saliency peaks define
  content-aware temporal windows instead of fixed segments.
- **Cross-modal relation map (CMRM)** — audio and video tokens are scored on a
  shared scale and semantically related tokens are retained together.
- **Diversity-preserving clustering** — residual K-medoids recover
  representative content that score-only pruning may miss.
- **Training-free integration** — no fine-tuning or additional learned module
  is required.
- **Strong efficiency–accuracy trade-off** — evaluated on five omnimodal video
  benchmarks with Qwen2.5-Omni-3B and 7B.

## Method

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Omni-Prune architecture">
</p>

Omni-Prune keeps all text tokens and allocates a global budget over the
audio-video sequence:

1. **Adaptive windowing:** align audio tokens with video frames, smooth the
   audio saliency curve, and use salient audio events as temporal boundaries.
2. **Unified scoring:** combine encoder-level attention with query relevance to
   rank audio and video tokens within every window.
3. **Cross-modal coupling:** construct an audio-video similarity map and retain
   semantically paired tokens jointly.
4. **Diversity recovery:** select residual medoids to preserve coverage of
   underrepresented content.

## Results

<p align="center">
  <img src="assets/results_radar.png" width="78%" alt="Results on five omnimodal benchmarks">
</p>

### Accuracy retention

| Backbone | Retained tokens | Daily-Omni | WorldSense | VideoMME | OmniVideoBench | FutureOmni | Normalized avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Omni-7B | 100% | 62.5 | 46.8 | 66.0 | 33.8 | 47.5 | 100.0% |
| **Omni-Prune 7B** | **45%** | **60.3** | **46.4** | **66.4** | **33.8** | **47.4** | **99.2%** |
| **Omni-Prune 7B** | **35%** | **60.4** | **46.2** | **66.3** | **34.3** | **46.5** | **99.0%** |
| Qwen2.5-Omni-3B | 100% | 61.9 | 46.4 | 62.8 | 33.6 | 46.5 | 100.0% |
| **Omni-Prune 3B** | **45%** | **58.8** | **45.9** | **63.3** | **32.6** | **47.0** | **98.6%** |
| **Omni-Prune 3B** | **35%** | **58.5** | **45.4** | **62.9** | **31.6** | **46.9** | **97.5%** |

### Efficiency on Daily-Omni

Measured on a single NVIDIA A6000 with FlashAttention enabled:

| Backbone | Setting | Peak GPU memory | Prefill time | Speedup |
| --- | --- | ---: | ---: | ---: |
| 7B | Full tokens | 28.7 GB | 899 ms | 1.00× |
| 7B | Omni-Prune (45%) | 22.5 GB | 345 ms | 2.61× |
| **7B** | **Omni-Prune (35%)** | **22.3 GB** | **277 ms** | **3.25×** |
| 3B | Full tokens | 18.4 GB | 567 ms | 1.00× |
| 3B | Omni-Prune (45%) | 12.9 GB | 175 ms | 3.24× |
| **3B** | **Omni-Prune (35%)** | **12.8 GB** | **156 ms** | **3.63×** |

## Installation

The current implementation expects an NVIDIA GPU and has been tested with
Python 3.10, PyTorch, Transformers, and FlashAttention.

```bash
git clone https://github.com/Yiming1120/Omni-Prune.git
cd Omni-Prune

conda create -n omniprune python=3.10 -y
conda activate omniprune

pip install torch torchvision transformers accelerate moviepy tqdm pyarrow
pip install flash-attn --no-build-isolation
pip install -e qwen-omni-utils
```

Download a Qwen2.5-Omni checkpoint separately; model weights are not included
in this repository.

## Quick Start

Import the patched model class and set the audio-video keep ratio:

```python
from omniprune.modeling_qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
)

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    "/path/to/Qwen2.5-Omni-7B",
    torch_dtype="auto",
    device_map="cuda:0",
    attn_implementation="flash_attention_2",
)

# Global keep ratio for audio-video tokens.
model.thinker.keep_ratio = 0.4
```

Before generation, provide the number of decoded video frames:

```python
model.thinker.nframes = videos[0].shape[0]
```

Setting `model.thinker.keep_ratio = None` disables pruning.

## Evaluation

Five benchmark entry points are provided:

| Benchmark | Script |
| --- | --- |
| Daily-Omni | `eval/eval_daily_omni.py` |
| FutureOmni | `eval/eval_futureomni.py` |
| OmniVideoBench | `eval/eval_omnivideobench.py` |
| VideoMME | `eval/eval_videomme.py` |
| WorldSense | `eval/eval_worldsense.py` |

Each script accepts:

| Argument | Description |
| --- | --- |
| `--OMNIPRUNE_KEEP_RATIO` | Audio-video keep ratio; use a negative value to disable pruning |
| `--num-gpus` | Number of worker processes; samples are split by rank |
| `--model_path` | Local Qwen2.5-Omni checkpoint path |

Example multi-GPU evaluation:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python eval/eval_daily_omni.py \
  --OMNIPRUNE_KEEP_RATIO 0.4 \
  --num-gpus 4 \
  --model_path /path/to/Qwen2.5-Omni-7B
```

Workers first write per-rank outputs such as
`evaluation_results_rank0.json`. After all workers finish, the scripts merge
them into `evaluation_results.json` and `accuracy_metrics.json`.

> Dataset paths are placeholders in the evaluation scripts. Update
> `DATA_PATH`, `VIDEO_ROOT`, or the corresponding dataset variables before
> running a benchmark.

## Repository Structure

```text
Omni-Prune/
├── assets/                         # README figures
├── eval/                           # Benchmark evaluation entry points
├── omniprune/
│   ├── modeling_qwen2_5_omni.py    # Patched Qwen2.5-Omni model
│   └── omniprune_units.py          # Unified token-pruning implementation
├── qwen-omni-utils/                # Local Qwen Omni preprocessing utilities
├── LICENSE
└── README.md
```

## Citation

The arXiv identifier and BibTeX entry will be added after the paper is
released.

## Acknowledgements

This project builds on
[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni),
[Qwen Omni Utils](https://github.com/QwenLM/Qwen2.5-Omni/tree/main/qwen-omni-utils),
and the Qwen2.5-Omni implementation in
[Transformers](https://github.com/huggingface/transformers).
The corresponding upstream copyright and attribution notices are retained in
the derived source files.

## License

This project is released under the [Apache License 2.0](LICENSE).
