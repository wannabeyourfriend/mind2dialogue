# Corpus utilities

These utilities support the main `mind2dialogue` command.

| Script | Purpose |
|---|---|
| `deduplicate_and_reorder_jsonl.py` | Deduplicates a supplied chat JSONL by message content and applies deterministic ordering. Run with `--help` for input/output options. |
| `print_behavior_blocks.py` | Prints the behavior guidance that each of the 16 behaviors adds to the user simulator's prompt. |

These utilities operate on supplied inputs; the paper's training mixture is on [Hugging Face](https://huggingface.co/datasets/wannabeyourfriend-hf/mind2dialogue).
