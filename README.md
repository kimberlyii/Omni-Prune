# Omni-Prune

Omni-Prune is a minimal inference-time token pruning patch for Qwen2.5-Omni.
It keeps text tokens, prunes audio/video tokens during prefill, and feeds the
shortened sequence into the original language model.

## Files

```text
omniprune/
  modeling_qwen2_5_omni.py   Patched Qwen2.5-Omni model
  omniprune_units.py         Audio/video token pruning function

eval/
  eval_daily_omni.py
  eval_futureomni.py
  eval_omnivideobench.py
  eval_videomme.py
  eval_worldsense.py

qwen-omni-utils/             Local Qwen-Omni utility package
```

## Model Hook

Use the patched model class:

```python
from omniprune.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    "/path/to/Qwen2.5-Omni-7B",
    torch_dtype="auto",
    device_map="cuda:0",
    attn_implementation="flash_attention_2",
)
model.thinker.keep_ratio = 0.4
```

Before generation, the eval scripts also set:

```python
model.thinker.nframes = videos[0].shape[0]
```

`keep_ratio < 0` disables pruning in the eval scripts by setting
`model.thinker.keep_ratio = None`.

## Evaluation

Each eval script has only three command-line arguments:

| Argument | Meaning |
| --- | --- |
| `--OMNIPRUNE_KEEP_RATIO` | Audio/video keep ratio. Use a negative value to disable pruning. |
| `--num-gpus` | Number of worker processes. Samples are split by rank. |
| `--model_path` | Qwen2.5-Omni checkpoint path. |

Example:

```bash
cd /path/to/Omni-Prune
CUDA_VISIBLE_DEVICES=0,1,2,3 python eval/eval_daily_omni.py \
    --OMNIPRUNE_KEEP_RATIO 0.4 \
    --num-gpus 4 \
    --model_path /path/to/Qwen2.5-Omni-7B
```

Available scripts:

Each multi-GPU run writes per-rank files first:

```text
evaluation_results_rank0.json
evaluation_results_rank1.json
...
```

After all ranks finish, the script writes:

```text
evaluation_results.json
accuracy_metrics.json
```

## Frame Caps

Only two eval scripts downsample decoded video frames before generation:

| Script | Cap |
| --- | --- |
| `eval/eval_futureomni.py` | `64` frames |
| `eval/eval_omnivideobench.py` | `256` frames |

Daily-Omni, Video-MME, and WorldSense do not apply an additional frame cap.


## Dependencies

The current scripts expect a Python environment with PyTorch, Transformers,
FlashAttention, MoviePy, tqdm, PyArrow, and the local `qwen-omni-utils` package.

Example setup:

```bash
conda create -n omniprune python=3.10 -y
conda activate omniprune
pip install torch torchvision transformers accelerate moviepy tqdm pyarrow
pip install flash-attn --no-build-isolation
pip install -e qwen-omni-utils
```

## Acknowledgements

This repository builds on
[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni),
[Qwen Omni Utils](https://github.com/QwenLM/Qwen2.5-Omni/tree/main/qwen-omni-utils),
and the Qwen2.5-Omni implementation in
[Transformers](https://github.com/huggingface/transformers).
The corresponding upstream copyright and attribution notices are retained in
the derived source files.

## License

This project is released under the [Apache License 2.0](LICENSE).
