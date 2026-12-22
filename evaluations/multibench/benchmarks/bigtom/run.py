"""BigToM Forward Belief and Forward Action MCQ evaluation.

Upstream: https://github.com/cicl-stanford/procedural-evals-tom

Evaluation semantics are preserved: 200 stories, each story rendered with
either `true_belief` or `false_belief` percept, asked as a two-way MCQ with
randomised (seed=0) option order, scored by 'a)' / 'b)' substring match
with a content-match fallback.

`--initial-belief omitted` drops the sentence that states the agent's initial
belief. Both-condition runs also report paired TB & FB accuracy. A request that
still fails after its retries stops the run instead of counting as a wrong answer.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from ...core import (
    add_common_llm_args,
    atomic_write_json,
    benchmark_data_dir,
    client_from_args,
    ensure_dir,
)

PROMPT_PATH = Path(__file__).with_name("prompt_evaluate.txt")
TASK_COLUMNS = {"forward_belief": (5, 8, 11), "forward_action": (7, 10, 13)}


def _load_instruction() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def _find_csv(user_path: str | None) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    root = benchmark_data_dir("bigtom")
    for cand in (root / "bigtom" / "bigtom.csv", root / "bigtom.csv"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"bigtom.csv not found under {root}")


def _build_story(
    row: list[str], condition: str, task: str, initial_belief: str
) -> tuple[str, str, str, str]:
    question, aware_answer, unaware_answer = (row[i] for i in TASK_COLUMNS[task])
    story_base = row[0]
    if initial_belief == "omitted":
        sentences = story_base.split(".")
        story_base = ".".join(sentences[:3] + sentences[4:5]) + "."
    if condition == "true_belief":
        return f"{story_base} {row[1]}", question, aware_answer, unaware_answer
    if condition == "false_belief":
        return f"{story_base} {row[2]}", question, unaware_answer, aware_answer
    raise ValueError(f"Unsupported condition: {condition}")


def _prepare_items(
    rows: list[list[str]],
    condition: str,
    instruction: str,
    seed: int,
    task: str = "forward_belief",
    initial_belief: str = "stated",
):
    rng = random.Random(seed)
    items = []
    for row in rows:
        story, question, true_ans, false_ans = _build_story(row, condition, task, initial_belief)
        answers = [true_ans, false_ans]
        rng.shuffle(answers)
        answer_key = "a)" if answers[0] == true_ans else "b)"
        mcq_q = f"{question}\nChoose one of the following:\na){answers[0]}\nb){answers[1]}"
        prompt = f"{instruction}\n\nStory: {story}\nQuestion: {mcq_q}\nAnswer:"
        items.append(
            {
                "prompt": prompt,
                "story": story,
                "question": question,
                "true_answer": true_ans,
                "answer_key": answer_key,
            }
        )
    return items


def _score(predicted: str, true_answer: str, answer_key: str) -> bool:
    p = predicted.lower()
    other = "b)" if answer_key == "a)" else "a)"
    if answer_key in p:
        return True
    if other in p:
        return False
    return true_answer.lower()[:20] in p


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BigToM forward-inference MCQ.")
    add_common_llm_args(ap)
    ap.add_argument(
        "--csv", default=None, help="Path to bigtom.csv (default: data/bigtom/bigtom/bigtom.csv)."
    )
    ap.add_argument("--condition", default="both", choices=["true_belief", "false_belief", "both"])
    ap.add_argument("--task", default="forward_belief", choices=list(TASK_COLUMNS))
    ap.add_argument(
        "--initial-belief",
        default="stated",
        choices=["stated", "omitted"],
        help="Whether the story states the agent's initial belief.",
    )
    return ap


def _run_name(args) -> str:
    return f"{args.model.replace('/', '_')}_{args.task}_{args.initial_belief}"


def _run_condition(client, rows, condition, instruction, args, out_dir):
    items = _prepare_items(rows, condition, instruction, args.seed, args.task, args.initial_belief)
    outputs = client.chat_batch(
        items,
        build_messages=lambda it: it["prompt"],
        workers=args.workers,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        desc=f"BigToM {args.task} {condition}",
        on_error="raise",
    )
    predictions = [
        {
            "story": it["story"][:100],
            "question": it["question"],
            "true_answer": it["true_answer"],
            "predicted": pred,
            "correct": _score(pred, it["true_answer"], it["answer_key"]),
        }
        for it, pred in zip(items, outputs)
    ]

    total = len(predictions)
    correct = sum(p["correct"] for p in predictions)
    accuracy = correct / max(total, 1)
    atomic_write_json(
        out_dir / f"results_{_run_name(args)}_{condition}.json",
        {
            "model": args.model,
            "task": args.task,
            "initial_belief": args.initial_belief,
            "condition": condition,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        },
    )
    atomic_write_json(out_dir / f"predictions_{_run_name(args)}_{condition}.json", predictions)
    print(f"BigToM {args.task} {condition}: accuracy={accuracy:.2%} ({correct}/{total})")
    return predictions


def paired_accuracy(true_belief, false_belief):
    """Require both answers to be correct for each CSV row."""
    if len(true_belief) != len(false_belief):
        raise ValueError("Paired conditions must contain the same number of rows")
    correct = sum(t["correct"] and f["correct"] for t, f in zip(true_belief, false_belief))
    return correct / max(len(true_belief), 1)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = ensure_dir(args.output_dir)
    instruction = _load_instruction()
    with _find_csv(args.csv).open(encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter=";"))
    if args.max_items:
        rows = rows[: args.max_items]

    client = client_from_args(args)
    conditions = ["true_belief", "false_belief"] if args.condition == "both" else [args.condition]
    predictions = {
        c: _run_condition(client, rows, c, instruction, args, out_dir) for c in conditions
    }
    summary = {
        "model": args.model,
        "task": args.task,
        "initial_belief": args.initial_belief,
        "accuracy": {
            c: sum(p["correct"] for p in items) / max(len(items), 1)
            for c, items in predictions.items()
        },
    }
    if args.condition == "both":
        summary["paired_tb_fb_accuracy"] = paired_accuracy(
            predictions["true_belief"], predictions["false_belief"]
        )
        print(f"BigToM {args.task} TB & FB: {summary['paired_tb_fb_accuracy']:.2%}")
    atomic_write_json(out_dir / f"summary_{_run_name(args)}.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
