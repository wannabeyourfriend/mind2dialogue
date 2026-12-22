# Evaluation

These are adapters for part of the paper's evaluation, not a complete reproduction harness.

| Command | Coverage |
|---|---|
| `bigtom` | Forward Belief and Forward Action multiple choice, with the paired accuracy the paper reports |
| `prefeval` | Explicit-preference generation, classification, response judging, and score aggregation |
| `personamem` | Launcher for the official PersonaMem-v2 code; multiple choice or generation |

Adapters for PersonaMem-v1, ToMi, implicit-preference PrefEval, ALOE, and MultiChallenge are not included, and neither are the paper's benchmark snapshots or result files. Before comparing numbers with the paper, match its protocol and the official benchmark versions.

## Setup

From the repository root:

```bash
uv pip install -e evaluations
uv run multibench list
```

Every adapter calls an OpenAI-compatible endpoint, such as a local vLLM server. Benchmark data is not redistributed and must be downloaded from its official source.

## BigToM

Pass the original semicolon-delimited CSV from the [BigToM repository](https://github.com/cicl-stanford/procedural-evals-tom):

```bash
uv run multibench run bigtom -- \
  --model your-served-model --api-base http://localhost:8000/v1 \
  --csv /path/to/bigtom.csv --task forward_belief --output-dir results/bigtom
```

| Option | Values |
|---|---|
| `--task` | `forward_belief` (default), `forward_action` |
| `--initial-belief` | `stated` (default), `omitted`: drops the sentence that states the agent's initial belief |
| `--condition` | `both` (default), `true_belief`, `false_belief` |

The paper's metric is `paired_tb_fb_accuracy`, which counts a scenario only when both its true-belief and false-belief variants are answered correctly. Scores depend strongly on `--initial-belief`, so report the setting with the score.

## PrefEval

Place or symlink the upstream `benchmark_dataset` directory at `evaluations/data/prefeval`, including `explicit_preference/`, `mcq_options/`, and `filtered_inter_turns.json`:

```bash
uv run multibench run prefeval -- \
  --model your-served-model --api-base http://localhost:8000/v1 \
  --topic travel_restaurant --stage all --inter-turns 2 \
  --judge-model your-judge-model --judge-api-base http://localhost:8001/v1 \
  --output-dir results/prefeval
```

`--stage all` runs generation, classification, judging, and aggregation. Set a judge explicitly; otherwise the evaluated model judges its own responses.

## PersonaMem-v2

Install the [official code](https://github.com/bowen-upenn/PersonaMem-v2) separately, then launch it through:

```bash
uv run multibench run personamem -- \
  --upstream-dir /path/to/PersonaMem-v2 --python /path/to/upstream-venv/bin/python \
  --model your-served-model --api-base http://localhost:8000/v1 \
  --benchmark-file /path/to/benchmark.csv --eval-mode mcq \
  --output-dir results/personamem
```

The official code controls inference and judging. The launcher does not judge generated responses; follow the upstream instructions for that stage.

## Sources and licenses

The adapters come from [p13n-eval-harness at f793763](https://github.com/wannabeyourfriend/p13n-eval-harness/tree/f793763f6089d91784e1d9673801a00b087a0ec8).

- [PrefEval](https://github.com/amazon-science/PrefEval): the prompt helpers and judge templates are adapted from Amazon Science's implementation under [CC BY-NC 4.0](multibench/benchmarks/prefeval/LICENSE). The root MIT license does not cover them.
- [BigToM](https://github.com/cicl-stanford/procedural-evals-tom): [MIT](multibench/benchmarks/bigtom/LICENSE), copyright Kanishk Gandhi, Jan-Philipp Fränken, Tobias Gerstenberg, and Noah D. Goodman (2023).
- [PersonaMem-v2](https://github.com/bowen-upenn/PersonaMem-v2): only the launcher is included.
- Everything else: the repository's [MIT license](../LICENSE).
