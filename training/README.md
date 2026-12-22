# Training M2D-Chat

Both trainers fine-tune a chat model with LoRA and compute the loss on assistant responses only. Inputs are chat records with a `messages` field, stored as JSONL, JSON, or Parquet. The persona and visible dialogue belong in the input; the simulator's state never does.

| Trainer | Libraries | Used for |
|---|---|---|
| `train.py` | Unsloth, TRL | Main results: 4-bit LoRA, two epochs |
| `train_peft.py` | transformers, PEFT | State-access and 7B/14B studies: 16-bit base weights |

## Run

From this directory, on a CUDA machine:

```bash
uv sync
uv run python train.py --config configs/qwen25_7b_instruct_mix_v6_r64_lr2e-4.yaml
uv run python train_peft.py --config configs/qwen3_8b_state_access.yaml
```

Set `data` in the configuration to your training file first. `model` accepts a Hugging Face model ID or a local path. Outputs go to `outputs/<run_name>/`: the adapter in `final/`, and `run_meta.json` with the configuration, data SHA-256, example count, and assistant-turn distribution. Nothing is logged to an external service by default.

## Configurations

All configurations share rank and alpha 64, learning rate 2e-4, batch size 1 with 8 accumulation steps, a cosine schedule, and seed 42.

| Configuration | Base model | Epochs | Max length | Training data in the paper |
|---|---|---:|---:|---|
| `qwen25_7b_instruct_mix_v6_r64_lr2e-4` | Qwen2.5-7B-Instruct | 2 | 16,384 | 8,244-example mixture |
| `qwen3_8b_state_access` | Qwen3-8B | 2 | 8,192 | 679 conversations per setting |
| `qwen25_7b_scale` | Qwen2.5-7B-Instruct | 1 | 4,096 | 4,422 examples |
| `qwen25_14b_scale` | Qwen2.5-14B-Instruct | 1 | 4,096 | The same 4,422 examples |

For the state-access study, build the data with `mind2dialogue build-state-access-data`, then train once per file (`train_own_state.jsonl`, `train_none_state.jsonl`, `train_other_state.jsonl`), changing `data` and `run_name`. The paper repeats each setting with three seeds.

## What is not included

- **The exact training files.** The 8,244-example mixture contains 3,312 dialogue and 4,932 QA examples (2,052 persona-memory multiple choice, 1,442 open-ended preference, and 1,438 preference classification). The Hugging Face release contains dialogues only, so training on it does not reproduce the paper's runs.
- **The Llama and OLMo configurations** and the data-fraction manifests.
- **Model weights.**

`train.py` is adapted from [p13n-training at 36a1a14](https://github.com/wannabeyourfriend/p13n-training/tree/36a1a14ce4c42708c13c73e2612b1fdce70431d3). The training code uses the repository's [MIT license](../LICENSE).
