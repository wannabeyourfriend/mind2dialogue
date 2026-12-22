# original_rewritten_selected_prompts_us.jsonl

M2D-Sim seeds for `mind2dialogue generate-conversations`: one JSON object per line, with 1,240 prompts across 62 US personas (20 each).

The `original` text and source-anchored `prompt_id` retain the upstream prompt provenance; `rewritten` is the persona-grounded user utterance used to start a new synthetic dialogue. These are generation seeds, not the released dialogue or QA training examples.

## Fields

| Field | Type | Description |
|---|---|---|
| `persona_id` | string | Profile this prompt belongs to, e.g. `profile_259` |
| `prompt_id` | string | Source dataset identifier, e.g. `open-r1/OpenR1-Math-220k_102002` |
| `original` | string | Original prompt text from source dataset |
| `rewritten` | string | Persona-voice rewritten prompt grounded in the profile's background and goals |

## Sources and licenses

The prefix of each `prompt_id` names the source dataset. The `original` text keeps the license of that source, and `rewritten` is derived from it.

| Source | Prompts | License stated by the source |
|---|---:|---|
| Artificial Hivemind | 627 | None found |
| `open-r1/OpenR1-Math-220k` | 148 | Apache-2.0 |
| `HuggingFaceH4/ultrachat_200k` | 148 | MIT |
| `m-a-p/CodeFeedback-Filtered-Instruction` | 114 | Apache-2.0 |
| `allenai/ai2_arc` | 55 | CC BY-SA 4.0 |
| MMLU | 37 | MIT |
| `yahma/alpaca-cleaned` | 33 | CC BY 4.0; the original Alpaca data is CC BY-NC 4.0 |
| `Muennighoff/mbpp` | 28 | CC BY 4.0 |
| TruthfulQA | 25 | Apache-2.0 |
| `databricks/databricks-dolly-15k` | 24 | CC BY-SA 3.0 |
| `HuggingFaceH4/mt_bench_prompts` | 1 | Apache-2.0 |
