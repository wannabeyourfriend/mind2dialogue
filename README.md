# Mind2Dialogue: Training Human-Aware Language Models through Shared-State User Simulation

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2609.15972)
[![arXiv](https://img.shields.io/badge/arXiv-2609.15972-b31b1b.svg)](https://arxiv.org/abs/2609.15972)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://wannabeyourfriend.github.io/mind2dialogue/)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging_Face-Dataset-yellow.svg)](https://huggingface.co/datasets/wannabeyourfriend-hf/mind2dialogue)
[![Tests](https://github.com/wannabeyourfriend/mind2dialogue/actions/workflows/tests.yml/badge.svg)](https://github.com/wannabeyourfriend/mind2dialogue/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

![Mind2Dialogue framework overview](docs/assets/overview.png)

People rarely state every belief, goal, or constraint behind a request, and assistant-training data rarely contains responses that account for what was left unsaid. Mind2Dialogue simulates that missing information. One evolving mental state per user drives the simulated user's messages and is shown to an Oracle assistant. A student model then learns from the Oracle's responses without ever seeing the state.

- **M2D-Sim** is the simulator: persona-grounded scenarios, state updates, and turn-level behavior control.
- **M2D-Corpus** is the generated data: dialogues and question-answering (QA) examples derived from them.
- **M2D-Chat** is a student model fine-tuned on M2D-Corpus.

## Results

Accuracy (%) before → after training on the full corpus mixture:

| Backbone | PrefEval generation | PersonaMem-v1 | PersonaMem-v2 (multiple choice) |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 23.4 → **56.8** | 49.9 → **56.4** | 32.0 → **42.0** |
| Llama-3.1-8B-Instruct | 24.5 → **65.4** | 42.1 → **48.4** | 23.9 → **37.5** |
| OLMo-3-7B-Instruct | 52.5 → **79.1** | 37.2 → **42.8** | 30.1 → **40.3** |

- **State access matters.** With the user turns held fixed, a student trained on responses written with the user's own state scores 5.4 points higher on PrefEval generation than one trained on responses written without it. Another user's state gives no gain.
- **The gains hold at 14B.** In a separate one-epoch study, PrefEval generation improves by 30.0 points for Qwen2.5-7B and 33.8 points for Qwen2.5-14B.
- **Theory-of-mind transfer depends on the backbone.** ToMi improves on all three backbones. BigToM improves on Qwen and Llama and declines on OLMo.

See the [paper](https://arxiv.org/abs/2609.15972) for all metrics, baselines, and ablations.

## Quick start

You need Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/wannabeyourfriend/mind2dialogue.git
cd mind2dialogue
uv sync
```

Run the programmatic quality checks on the two bundled [sample conversations](samples/). This needs no API key:

```bash
uv run mind2dialogue check-quality --conversations-dir samples --skip-judges
```

To generate data, configure an OpenAI-compatible endpoint:

```bash
cp .env.example .env
```

```bash
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your-api-key
MODEL_NAME=gpt-4o-mini
```

M2D-Corpus was generated with GPT-4o-mini, which wrote both the user turns and the Oracle responses. Then simulate one conversation:

```bash
uv run mind2dialogue generate-conversations \
  --persona-ids profile_259 --max-prompts 1 --output-dir output/example
```

This writes two files:

| Output | Contents |
|---|---|
| `output/example/conversations/full/profile_259/*.json` | The dialogue with its state and behavior trajectories |
| `output/example/training_data/train_full.jsonl` | The student's view: persona and visible dialogue, without the state |

Every command resumes where it stopped and exits with an error if any item failed, so rerun the same command to retry. Without `--persona-ids` and `--max-prompts`, the command covers all 1,240 seeds, so check a small run first.

## Pipeline

```mermaid
flowchart LR
    P[Personas and scenarios] --> S[Shared user state]
    S --> U[Simulated user]
    S --> O[Oracle assistant]
    U <--> O
    O --> Q[Quality control]
    Q --> D[Dialogue examples]
    Q --> A[QA examples]
    D --> T[Student model]
    A --> T
```

### 1. Simulate conversations

`generate-conversations` starts from [rewritten user prompts](data/rewritten_prompts/README.md). `generate-scenarios` starts from persona-specific scenarios:

```bash
uv run mind2dialogue generate-scenarios \
  --constructor lifelong --persona-ids profile_259 --max-scenarios 1 \
  --output-dir output/scenario_example
```

The scenario families are `lifelong`, `high_frequency`, and `affective`. Released scenarios are reused when they exist, and new ones are saved under `<output-dir>/scenarios`. Use `--profiles` to choose another country's personas.

`--ablation` selects the simulator components:

| Setting | State tracking | Behavior controller | Assistant sees |
|---|---|---|---|
| `full` (default) | Yes | Yes | Persona, history, state |
| `no_behavior` | Yes | No | Persona, history, state |
| `no_state` | No | No | Persona, history |
| `oracle_profile_only` | No | Yes | Persona, history |

### 2. Check quality and build QA examples

```bash
uv run mind2dialogue check-quality \
  --conversations-dir output/example/conversations/full \
  --output-dir output/example/quality_control

uv run mind2dialogue build-question-answering-data \
  --conversations-dir output/example/conversations/full \
  --quality-control-results output/example/quality_control/qc_results.jsonl \
  --output-dir output/example/qa
```

Quality control runs four programmatic checks and two model judges, and only tier-A conversations become QA examples. The three QA formats are `personamem_mcq`, `prefeval_gen`, and `lamp_cls` (preference classification). Their content comes from the simulated dialogues, not from benchmark questions.

### 3. Vary the Oracle's access to the state

This command keeps the user turns fixed and rewrites the first four assistant replies of each conversation in three ways: with the user's own state, with no state, and with another user's state.

```bash
uv run mind2dialogue build-state-access-data \
  --conversations-dir output/conversations/full \
  --output-dir output/state_access
```

It needs conversations from several personas, because each user is paired with another one. It writes three matched training files that differ only in the assistant replies.

### 4. Train and evaluate

[`training/`](training/README.md) contains the LoRA trainers and run configurations. [`evaluations/`](evaluations/README.md) contains the benchmark adapters.

## What is released

| Component | Released | Not included |
|---|---|---|
| Simulator | Full pipeline, prompts, behavior catalog, ablation settings | – |
| Inputs | 289 personas, 1,240 rewritten prompts, 911 scenario seeds | Raw upstream prompt collection |
| Dialogues | 7,570 dialogues and 1,757 scenario seeds on [Hugging Face](https://huggingface.co/datasets/wannabeyourfriend-hf/mind2dialogue) | – |
| Training mixture | Code that builds each example type | The exact 8,244-example mixture and its 4,932 QA examples |
| State-access study | Teacher prompt, data builder, student configuration | The study's source conversations and teacher replies |
| Training | Qwen2.5-7B main recipe; 7B, 14B, and Qwen3-8B study configurations | Llama and OLMo configurations; model weights |
| Evaluation | PrefEval (explicit preferences), BigToM Forward Belief and Forward Action, PersonaMem-v2 launcher | PersonaMem-v1, ToMi, implicit PrefEval, ALOE, and MultiChallenge adapters |

Newly generated data will differ from the released corpus because the models are sampled. Regenerating the data does not recover the exact training mixture.

## Limitations and responsible use

- All personas, mental states, and conversations are synthetic. The state is a simulation variable with a hand-designed schema, not a measurement of anyone's mind.
- The dialogues inherit the biases of the models that generated them, including stereotypes tied to country, occupation, or personality.
- Models that infer goals and emotions can be misused for profiling or manipulation. Do not use this work to target people or to make consequential decisions about them.
- The data is not a source of medical, legal, financial, or mental-health advice.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```

The tests replay scripted model responses, so they need no API key or GPU. [`scripts/`](scripts/README.md) documents the corpus utilities.

## License

- **Code:** [MIT](LICENSE). The PrefEval helpers are [CC BY-NC 4.0](evaluations/multibench/benchmarks/prefeval/LICENSE) and the BigToM material is [MIT](evaluations/multibench/benchmarks/bigtom/LICENSE) from their original authors.
- **Data:** our contributions are CC BY 4.0. The original prompts behind the rewritten ones keep their [upstream licenses](data/rewritten_prompts/README.md#sources-and-licenses).

## Citation

```bibtex
@inproceedings{wang2027mind2dialogue,
  title     = {Mind2Dialogue: Training Human-Aware Language Models through Shared-State User Simulation},
  author    = {Zixuan Wang and Yufan Zhou and Jinzhou Tang and Xinle Yu and Chengjun Wu and Lyumanshan Ye and Zhaoxiang Feng and Letian Peng and Adyasha Patra and Fan Bai and Enze Ma and Zhengding Hu and Jianyang Gu and Zhao Wang and Yufei Ding and Jingbo Shang and Tianmin Shu and Zhiting Hu and Zhen Wang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.15972}
}
```
