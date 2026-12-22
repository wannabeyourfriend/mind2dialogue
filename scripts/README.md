# Corpus utilities

These utilities support the main `mind2dialogue` command.

| Script | Purpose |
|---|---|
| `deduplicate_and_reorder_jsonl.py` | Deduplicates a supplied chat JSONL by message content and applies deterministic ordering. Run with `--help` for input/output options. |
| `plot_corpus_composition.py` | Regenerates the scenario and specialization composition plots from `corpus_composition_data.json`; both panels describe the paper's 6,330-conversation analysis subset. Requires `matplotlib` and writes `donuts_scenario.pdf` and `donuts_specialization.pdf` beside the script. |
| `print_behavior_blocks.py` | Prints the behavior guidance that each of the 16 behaviors adds to the user simulator's prompt. |

These utilities operate on supplied inputs; they do not reconstruct the paper's historical training mixture.
