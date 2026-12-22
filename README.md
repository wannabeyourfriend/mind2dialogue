# Mind2Dialogue: Training Human-Aware Language Models through Shared-State User Simulation

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2609.15972)
[![arXiv](https://img.shields.io/badge/arXiv-2609.15972-b31b1b.svg)](https://arxiv.org/abs/2609.15972)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://wannabeyourfriend.github.io/mind2dialogue/)
[![Dataset](https://img.shields.io/badge/Hugging_Face-Dataset-yellow.svg)](https://huggingface.co/datasets/wannabeyourfriend-hf/mind2dialogue)

![Mind2Dialogue framework overview](docs/assets/overview.png)

Mind2Dialogue simulates a user's evolving mental state and uses it twice: to drive the simulated user's messages and to inform an Oracle assistant's responses. A student model learns from those responses without ever seeing the state.

This repo supports:

- Conversation simulation (M2D-Sim)
- Quality control and QA construction (M2D-Corpus)
- The state-access study
- Student training (M2D-Chat) and evaluation

## Setup

Requirements:

- Python 3.10+
- `uv`
- an OpenAI-compatible API endpoint
- a CUDA GPU (training only)

Install dependencies:

```bash
git clone https://github.com/wannabeyourfriend/mind2dialogue.git
cd mind2dialogue
uv sync
cp .env.example .env
```

Set the endpoint and model in `.env`:

```bash
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your-api-key
MODEL_NAME=gpt-4o-mini
```

Check the installation on the bundled samples, without an API key:

```bash
uv run mind2dialogue check-quality \
  --conversations-dir samples --output-dir output/samples_check --skip-judges
```

## Run

### 1. Simulate conversations

From rewritten user prompts:

```bash
uv run mind2dialogue generate-conversations \
  --persona-ids profile_259 --max-prompts 1
```

From persona-specific scenarios (`lifelong`, `high_frequency`, or `affective`):

```bash
uv run mind2dialogue generate-scenarios \
  --constructor lifelong --persona-ids profile_259 --max-scenarios 1
```

Remove `--persona-ids` and the `--max-*` limit to run every persona. Use `--ablation` to switch simulator components off:

| `--ablation` | User state | Behavior controller | Oracle sees the state |
|---|:---:|:---:|:---:|
| `full` (default) | ✓ | ✓ | ✓ |
| `no_behavior` | ✓ | | ✓ |
| `oracle_profile_only` | | ✓ | |
| `no_state` | | | |

### 2. Check quality

```bash
uv run mind2dialogue check-quality \
  --conversations-dir output/conversations/full
```

### 3. Build QA examples

```bash
uv run mind2dialogue build-question-answering-data \
  --conversations-dir output/conversations/full \
  --quality-control-results output/quality_control/qc_results.jsonl
```

### 4. Build the state-access data

Rewrite the assistant replies with the user's own state, no state, or another user's state, keeping the user turns fixed. This needs conversations from several personas.

```bash
uv run mind2dialogue build-state-access-data \
  --conversations-dir output/conversations/full
```

### 5. Train

Download the paper's training mixture and train on it:

```bash
cd training
uv sync
uv run hf download wannabeyourfriend-hf/mind2dialogue \
  --repo-type dataset --include "data/training_mixture/*" --local-dir .
uv run python train.py --config configs/qwen25_7b_instruct_mix_v6_r64_lr2e-4.yaml
```

See [`training/README.md`](training/README.md) for the other configs.

### 6. Evaluate

From the repository root, against a served model:

```bash
uv pip install -e evaluations
uv run multibench run bigtom -- \
  --model your-served-model --api-base http://localhost:8000/v1 \
  --csv /path/to/bigtom.csv --output-dir results/bigtom
```

See [`evaluations/README.md`](evaluations/README.md) for PrefEval and PersonaMem-v2.

## Outputs

Generated data is written under `output/`; change it with `--output-dir`.

- `conversations/<ablation>/` for dialogues with their state and behavior trajectories (`deep_<ablation>/` when they start from scenarios)
- `training_data/` for student-view dialogues, with the state removed
- `scenarios/` for newly constructed scenarios
- `quality_control/qc_results.jsonl` and `qc_summary.json` for quality tiers
- `question_answering/<format>.jsonl` for QA examples
- `state_access/train_{own,none,other}_state.jsonl` for the matched training sets

## Notes

- Rerun a command to resume it. Finished items are skipped, and a run with failed items exits with an error.
- Personas, prompts, and scenario seeds are in [`data/`](data/README.md). The 7,570 dialogues and the 8,244-example training mixture are on [Hugging Face](https://huggingface.co/datasets/wannabeyourfriend-hf/mind2dialogue).
- Not included: model weights, the Llama and OLMo configs, and adapters for PersonaMem-v1, ToMi, implicit PrefEval, ALOE, and MultiChallenge.
- All personas and mental states are synthetic. The state is a simulation variable, not a measurement of a real person.
- To run the tests: `uv sync --extra dev`, then `uv run pytest`.

## License

Code is [MIT](LICENSE), except the [PrefEval helpers](evaluations/multibench/benchmarks/prefeval/LICENSE) (CC BY-NC 4.0). Data is CC BY 4.0, except the upstream prompts, which keep their [source licenses](data/rewritten_prompts/README.md#sources-and-licenses).

## Citation

If you have questions, please open an issue. If you find this work helpful, please cite:

```bibtex
@inproceedings{wang2027mind2dialogue,
  title     = {Mind2Dialogue: Training Human-Aware Language Models through Shared-State User Simulation},
  author    = {Wang, Zixuan and Zhou, Yufan and Tang, Jinzhou and Yu, Xinle and Wu, Chengjun and Ye, Lyumanshan and Feng, Zhaoxiang and Peng, Letian and Patra, Adyasha and Bai, Fan and Ma, Enze and Hu, Zhengding and Gu, Jianyang and Wang, Zhao and Ding, Yufei and Shang, Jingbo and Shu, Tianmin and Hu, Zhiting and Wang, Zhen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.15972}
}
```
