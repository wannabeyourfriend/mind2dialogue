from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger("mind2dialogue")

ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILES = ROOT / "data" / "refined_persona_profiles" / "summary_refined_profiles_us.jsonl"
DEFAULT_PROMPTS = (
    ROOT / "data" / "rewritten_prompts" / "original_rewritten_selected_prompts_us.jsonl"
)
SCENARIOS_DIR = ROOT / "data" / "deep_scenarios"

ABLATIONS = ["full", "no_behavior", "no_state", "oracle_profile_only"]
QUESTION_ANSWERING_STYLES = ["personamem_mcq", "prefeval_gen", "lamp_cls"]
SCENARIO_CONSTRUCTORS = {
    "lifelong": "simulator_lifelong_scenario_constructor",
    "high_frequency": "simulator_high_frequency_scenario_constructor",
    "affective": "simulator_affective_scenario_constructor",
}


def personas_by_id(path: Path | str | None) -> dict[str, Any]:
    from user_simulator.data import load_personas

    return {p.id: p for p in load_personas(Path(path) if path else DEFAULT_PROFILES)}


def select_personas(personas: dict[str, Any], ids: Sequence[str] | None) -> dict[str, Any]:
    if not ids:
        return personas
    unknown = sorted(set(ids) - set(personas))
    if unknown:
        raise SystemExit(f"Persona IDs not found in the profile file: {', '.join(unknown)}")
    keep = set(ids)
    return {pid: p for pid, p in personas.items() if pid in keep}


async def gather_bounded(
    factories: Sequence[Callable[[], Awaitable[Any]]], concurrency: int
) -> list[Any]:
    sem = asyncio.Semaphore(concurrency)

    async def _run(make: Callable[[], Awaitable[Any]]) -> Any:
        async with sem:
            return await make()

    return await asyncio.gather(*[_run(f) for f in factories])


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self._lock = asyncio.Lock()
        self.path = path
        self.n = 0

    async def write(self, obj: dict) -> None:
        async with self._lock:
            self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self._fh.flush()
            self.n += 1

    def close(self) -> None:
        self._fh.close()


def _exit_on_failures(failed: int, total: int, what: str) -> None:
    if failed:
        raise SystemExit(f"{failed} of {total} {what} failed; see the log above.")


async def _run_rollouts(
    tasks: Sequence[tuple[Any, str, str, dict]],
    config: Any,
    args: argparse.Namespace,
    run_tag: str,
    llm: Any,
    output_root: Path,
) -> None:
    """Roll out `(persona, seed_id, opening_message, extra_fields)` tasks and write their records."""
    from user_simulator.data import save_json
    from user_simulator.simulator import rollout_conversation
    from user_simulator.supervised_finetuning import build_training_instance

    logger.info("[%s] %d rollouts, concurrency=%d", run_tag, len(tasks), args.concurrency)
    conv_dir = output_root / "conversations" / run_tag
    sft = JsonlWriter(output_root / "training_data" / f"train_{run_tag}.jsonl")
    counter: Counter[str] = Counter()

    async def rollout_one(persona: Any, seed_id: str, opening: str, extra: dict) -> None:
        safe_id = seed_id.replace("/", "_").replace("\\", "_")
        conv_path = conv_dir / persona.id / f"{safe_id}.json"
        if not opening or conv_path.exists():
            counter["skipped"] += 1
            return
        try:
            session = await rollout_conversation(
                persona,
                opening,
                seed_id,
                llm,
                max_turns=args.max_turns,
                min_turns=args.min_turns,
                config=config,
            )
            session["profile_summary"] = persona.refined_summary
            session["behavioral_metadata"] = persona.behavioral_metadata
            session.update(extra)
            save_json(session, conv_path)
            instance = build_training_instance(session, config)
            if instance:
                await sft.write(instance)
        except Exception as e:  # noqa: BLE001
            counter["failed"] += 1
            logger.error("[%s/%s/%s] %s: %s", run_tag, persona.id, seed_id, type(e).__name__, e)
            return
        counter["done"] += 1
        if counter["done"] % 10 == 0:
            logger.info("[%s] %d/%d done", run_tag, counter["done"], len(tasks))

    try:
        await gather_bounded([lambda t=t: rollout_one(*t) for t in tasks], args.concurrency)
    finally:
        sft.close()
    logger.info(
        "[%s] done=%d skipped=%d failed=%d | conversations: %s | training data: %s | %s",
        run_tag,
        counter["done"],
        counter["skipped"],
        counter["failed"],
        conv_dir,
        sft.path,
        llm.stats,
    )
    _exit_on_failures(counter["failed"], len(tasks), "rollouts")


async def command_generate_conversations(args: argparse.Namespace) -> None:
    from user_simulator.ablation import AblationConfig
    from user_simulator.data import LLM, SIM_MODEL, read_jsonl

    config = AblationConfig.from_name(args.ablation)
    personas = select_personas(personas_by_id(args.profiles), args.persona_ids)

    seeds = defaultdict(list)
    for row in read_jsonl(Path(args.prompts_jsonl)):
        if row["persona_id"] in personas:
            seeds[row["persona_id"]].append(row)
    if not seeds:
        raise SystemExit(f"No seed in {args.prompts_jsonl} belongs to a selected persona.")

    tasks = [
        (
            personas[pid],
            row.get("prompt_id", "unknown"),
            row.get("rewritten") or row.get("prompt_text", ""),
            {},
        )
        for pid in sorted(seeds)
        for row in seeds[pid][: args.max_prompts]
    ]
    llm = LLM(model=SIM_MODEL, max_concurrent=args.concurrency)
    await _run_rollouts(tasks, config, args, config.name, llm, Path(args.output_dir))


async def _build_scenarios(
    persona: Any, llm: Any, template: str, config: Any, family: str, cache_dir: Path, force: bool
) -> list[dict]:
    """Return the persona's scenarios, reading the run's cache, then the released seeds."""
    from user_simulator.data import load_json, save_json
    from user_simulator.prompts import render

    name = f"{persona.id}__{family}.json"
    if not force:
        for path in (cache_dir / name, SCENARIOS_DIR / name):
            if path.exists():
                return load_json(path)

    metadata = (
        json.dumps(persona.behavioral_metadata, indent=2, ensure_ascii=False)
        if persona.behavioral_metadata
        else "N/A"
    )
    prompt = render(
        template,
        profile_summary=persona.refined_summary,
        profile_block=persona.refined_summary,
        behavior_metadata=metadata,
        persona_id=persona.id,
    )
    data = await llm.chat_json(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Generate the scenarios JSON now."},
        ],
        temperature=config.scenario_constructor_temperature,
        max_tokens=config.scenario_constructor_max_tokens,
    )
    scenarios = data.get("scenarios")
    if not scenarios:
        raise ValueError(f"No scenarios returned for {persona.id} ({family})")
    for i, s in enumerate(scenarios):
        sid = (s.get("scenario_id") or f"{persona.id}_scenario_{i}").replace(
            "{persona_id}", persona.id
        )
        s["scenario_id"] = sid if sid.startswith(f"{family}_") else f"{family}_{sid}"
    save_json(scenarios, cache_dir / name)
    logger.info("Constructed %d scenarios for %s (%s)", len(scenarios), persona.id, family)
    return scenarios


async def command_generate_scenarios(args: argparse.Namespace) -> None:
    from user_simulator.ablation import AblationConfig
    from user_simulator.data import LLM, SIM_MODEL
    from user_simulator.prompts import load_prompt

    config = AblationConfig.from_name(args.ablation)
    template = load_prompt(SCENARIO_CONSTRUCTORS[args.constructor])
    personas = list(select_personas(personas_by_id(args.profiles), args.persona_ids).values())
    output_root = Path(args.output_dir)

    llm = LLM(model=SIM_MODEL, max_concurrent=args.concurrency)
    per_persona = await asyncio.gather(
        *[
            _build_scenarios(
                p,
                llm,
                template,
                config,
                args.constructor,
                output_root / "scenarios",
                args.force_reconstruct,
            )
            for p in personas
        ]
    )
    tasks = [
        (
            persona,
            s.get("scenario_id", "unknown"),
            s.get("initial_prompt", ""),
            {
                "scenario_category": s.get("category", ""),
                "scenario_context_note": s.get("context_note", ""),
                "initial_prompt": s.get("initial_prompt", ""),
                "source": "deep_scenario",
            },
        )
        for persona, scenarios in zip(personas, per_persona)
        for s in scenarios[: args.max_scenarios]
    ]
    await _run_rollouts(tasks, config, args, f"deep_{config.name}", llm, output_root)


def _summarize_qc(results_path: Path, summary_path: Path) -> dict:
    from user_simulator.data import read_jsonl

    results = read_jsonl(results_path)
    tier_counts = Counter(r["tier"] for r in results)
    d5_dist = Counter(r["d5_persona_consistency"] for r in results)
    d6_dist = Counter(r["d6_conflict"] or "null" for r in results)
    summary = {
        "total": len(results),
        "tier_counts": dict(tier_counts),
        "tier_pass_rate": tier_counts["A"] / len(results) if results else 0.0,
        "failed_dim_counts": dict(Counter(d for r in results for d in r["failed_dims"])),
        "d5_distribution": {str(k): v for k, v in d5_dist.items()},
        "d6_distribution": dict(d6_dist),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _conversation_files(directory: Path, sample: int | None) -> list[Path]:
    files = sorted(directory.rglob("*.json"))[:sample]
    if not files:
        raise SystemExit(f"No conversation JSON files found in {directory}")
    logger.info("Found %d conversations in %s", len(files), directory)
    return files


async def command_check_quality(args: argparse.Namespace) -> None:
    from user_simulator.data import LLM, load_json, read_jsonl
    from user_simulator.quality_control import score_conversation

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "qc_results.jsonl"
    personas = personas_by_id(args.profiles_jsonl)
    conv_files = _conversation_files(Path(args.conversations_dir).resolve(), args.sample)

    scored = set()
    if results_path.exists():
        scored = {(r["persona_id"], r["scenario_id"]) for r in read_jsonl(results_path)}
        logger.info("Resuming: %d existing results", len(scored))

    llm = None
    if not args.skip_judges:
        judge_model = os.getenv("JUDGE_MODEL") or args.judge_model
        llm = LLM(model=judge_model, max_concurrent=args.concurrency, log_calls=args.log_calls)
        logger.info("Judge model: %s", judge_model)

    writer = JsonlWriter(results_path)
    counter: Counter[str] = Counter()

    async def score_one(path: Path) -> None:
        try:
            conv = load_json(path)
            if (conv.get("persona_id", ""), conv.get("prompt_id", "")) in scored:
                counter["skipped"] += 1
                return
            persona = personas.get(conv.get("persona_id", ""))
            result = await score_conversation(conv, persona, llm, skip_judges=args.skip_judges)
        except Exception:  # noqa: BLE001
            logger.exception("Scoring failed for %s", path)
            counter["failed"] += 1
            return
        await writer.write(result.to_dict())
        counter["done"] += 1
        if counter["done"] % 50 == 0:
            logger.info("Progress: %d/%d", counter["done"], len(conv_files))

    t0 = time.time()
    try:
        await gather_bounded([lambda p=p: score_one(p) for p in conv_files], args.concurrency)
    finally:
        writer.close()
    summary = _summarize_qc(results_path, out_dir / "qc_summary.json")
    logger.info(
        "Done in %.1fs: scored=%d skipped=%d failed=%d | tiers=%s pass-rate=%.3f",
        time.time() - t0,
        counter["done"],
        counter["skipped"],
        counter["failed"],
        summary["tier_counts"],
        summary["tier_pass_rate"],
    )
    _exit_on_failures(counter["failed"], len(conv_files), "conversations")


async def command_build_question_answering_data(args: argparse.Namespace) -> None:
    from user_simulator.data import LLM, load_json, read_jsonl
    from user_simulator.question_answering import (
        QuestionAnsweringStyle,
        generate_for_conversation,
        question_answering_item_to_training_line,
    )

    out_dir = Path(args.output_dir).resolve()
    personas = personas_by_id(args.profiles_jsonl)
    conv_files = _conversation_files(Path(args.conversations_dir).resolve(), args.sample)
    tier_a = None
    if args.quality_control_results:
        tier_a = {
            (r["persona_id"], r["scenario_id"])
            for r in read_jsonl(Path(args.quality_control_results))
            if r["tier"] == "A"
        }
        logger.info("Loaded %d tier-A conversations", len(tier_a))
    styles = [QuestionAnsweringStyle(s) for s in args.styles]

    llm = LLM(model=args.generator_model, max_concurrent=args.concurrency, log_calls=args.log_calls)
    paths = {s: out_dir / f"{s.value}.jsonl" for s in styles}
    built = {
        (style, row["metadata"]["persona_id"], row["metadata"]["scenario_id"])
        for style, path in paths.items()
        if path.exists()
        for row in read_jsonl(path)
    }
    writers = {s: JsonlWriter(path) for s, path in paths.items()}
    counter: Counter[str] = Counter()

    async def process_one(path: Path) -> None:
        try:
            session = load_json(path)
        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to load %s: %s", path, e)
            counter["failed"] += 1
            return
        pid, sid = session.get("persona_id", ""), session.get("prompt_id", "")
        if tier_a is not None and (pid, sid) not in tier_a:
            counter["skipped"] += 1
            return
        counter["convs"] += 1
        for style in styles:
            if (style, pid, sid) in built:
                counter["skipped"] += 1
                continue
            try:
                item = await generate_for_conversation(personas.get(pid), session, style, llm)
            except Exception as e:  # noqa: BLE001
                logger.warning("Generation failed %s/%s/%s: %s", pid, sid, style.value, e)
                counter["failed"] += 1
                continue
            if item is None:
                counter["dropped"] += 1
                continue
            await writers[style].write(question_answering_item_to_training_line(item, session))
            counter["items"] += 1
            if counter["items"] % 25 == 0:
                logger.info("Progress: %d items (%d convs)", counter["items"], counter["convs"])

    t0 = time.time()
    try:
        await gather_bounded([lambda p=p: process_one(p) for p in conv_files], args.concurrency)
    finally:
        for w in writers.values():
            w.close()
    logger.info(
        "Done in %.1fs: items=%d convs=%d skipped=%d dropped=%d failed=%d | %s",
        time.time() - t0,
        counter["items"],
        counter["convs"],
        counter["skipped"],
        counter["dropped"],
        counter["failed"],
        llm.stats,
    )
    for s, w in writers.items():
        logger.info("  %s: %s (%d lines)", s.value, w.path, w.n)
    _exit_on_failures(counter["failed"], len(conv_files) * len(styles), "items")


async def command_build_state_access_data(args: argparse.Namespace) -> None:
    from user_simulator.data import LLM, load_json, read_jsonl
    from user_simulator.state_access import (
        STATE_SOURCES,
        build_matched_examples,
        build_requests,
        generate_reply,
        passes_checks,
        reply_key,
    )

    out_dir = Path(args.output_dir).resolve()
    replies_path = out_dir / "teacher_replies.jsonl"
    personas = personas_by_id(args.profiles_jsonl)
    sessions = []
    for path in _conversation_files(Path(args.conversations_dir).resolve(), args.sample):
        session = load_json(path)
        if session["ablation"] not in ("full", "no_behavior"):
            raise SystemExit(f"{path} has no user states; use --ablation full or no_behavior.")
        if await passes_checks(session, personas.get(session["persona_id"])):
            sessions.append(session)
    if not sessions:
        raise SystemExit("No conversation passes the programmatic quality checks.")
    logger.info("Using %d conversations that pass the programmatic checks", len(sessions))

    replies = {}
    if replies_path.exists():
        replies = {reply_key(r): r["reply"] for r in read_jsonl(replies_path)}
    requests = [r for r in build_requests(sessions) if reply_key(r) not in replies]
    logger.info("Teacher replies: %d cached, %d to generate", len(replies), len(requests))

    llm = LLM(model=args.teacher_model, max_concurrent=args.concurrency, log_calls=args.log_calls)
    writer = JsonlWriter(replies_path)
    failed = 0

    async def generate_one(request: dict) -> None:
        nonlocal failed
        try:
            reply = await generate_reply(request, llm)
        except Exception as e:  # noqa: BLE001
            failed += 1
            logger.error("%s: %s: %s", reply_key(request), type(e).__name__, e)
            return
        replies[reply_key(request)] = reply
        record = {k: request[k] for k in ("persona_id", "prompt_id", "turn", "state_source")}
        await writer.write({**record, "teacher_model": llm.model, "reply": reply})

    try:
        await gather_bounded([lambda r=r: generate_one(r) for r in requests], args.concurrency)
    finally:
        writer.close()
    _exit_on_failures(failed, len(requests), "teacher replies")

    examples = await build_matched_examples(sessions, replies, personas)
    for source in STATE_SOURCES:
        path = out_dir / f"train_{source}_state.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in examples[source])
        logger.info("%s: %d conversations", path, len(examples[source]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mind2dialogue",
        description="Generate, check and convert Mind2Dialogue conversations.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_command(name: str, func: Callable, help_text: str, concurrency: int = 40):
        sp = sub.add_parser(
            name,
            help=help_text,
            description=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        sp.add_argument(
            "--concurrency", type=int, default=concurrency, help="Max concurrent LLM calls"
        )
        sp.set_defaults(func=func)
        return sp

    def add_rollout_args(sp):
        sp.add_argument(
            "--ablation", default="full", choices=ABLATIONS, help="Simulator components to use"
        )
        sp.add_argument("--max-turns", type=int, default=12, help="Max user turns")
        sp.add_argument(
            "--min-turns", type=int, default=3, help="Min user turns before the user may leave"
        )
        sp.add_argument("--persona-ids", nargs="*", help="Only use these persona IDs")
        sp.add_argument("--profiles", default=str(DEFAULT_PROFILES), help="Persona JSONL file")
        sp.add_argument("--output-dir", default=str(ROOT / "output"), help="Output directory")

    def add_conversation_args(sp):
        sp.add_argument(
            "--conversations-dir", required=True, help="Directory of conversation JSONs (recursive)"
        )
        sp.add_argument(
            "--profiles-jsonl", default=str(DEFAULT_PROFILES), help="Persona JSONL file"
        )
        sp.add_argument("--sample", type=int, help="Only use the first N conversations")
        sp.add_argument("--log-calls", action="store_true", help="Log every LLM call to JSONL")

    sp = add_command(
        "generate-conversations",
        command_generate_conversations,
        "Generate conversations from the rewritten persona prompts",
        concurrency=80,
    )
    add_rollout_args(sp)
    sp.add_argument("--max-prompts", type=int, help="Max prompts per persona")
    sp.add_argument(
        "--prompts-jsonl",
        default=str(DEFAULT_PROMPTS),
        help="Seed JSONL with persona_id, prompt_id and rewritten (or prompt_text)",
    )

    sp = add_command(
        "generate-scenarios",
        command_generate_scenarios,
        "Construct scenarios for each persona, then generate conversations from them",
    )
    add_rollout_args(sp)
    sp.add_argument(
        "--constructor",
        default="lifelong",
        choices=list(SCENARIO_CONSTRUCTORS),
        help="Scenario family",
    )
    sp.add_argument("--max-scenarios", type=int, help="Max scenarios per persona")
    sp.add_argument(
        "--force-reconstruct",
        action="store_true",
        help="Construct new scenarios even if released or cached ones exist",
    )

    sp = add_command(
        "check-quality",
        command_check_quality,
        "Score conversations and sort them into quality tiers A, B and C",
    )
    add_conversation_args(sp)
    sp.add_argument(
        "--output-dir",
        default=str(ROOT / "output" / "quality_control"),
        help="Where qc_results.jsonl and qc_summary.json go",
    )
    sp.add_argument(
        "--skip-judges", action="store_true", help="Run only the four programmatic checks"
    )
    sp.add_argument(
        "--judge-model", default="gpt-4o-mini", help="Judge model; JUDGE_MODEL takes precedence"
    )

    sp = add_command(
        "build-question-answering-data",
        command_build_question_answering_data,
        "Build QA training data from generated conversations",
    )
    add_conversation_args(sp)
    sp.add_argument(
        "--output-dir",
        default=str(ROOT / "output" / "question_answering"),
        help="Where the per-style JSONL files go",
    )
    sp.add_argument(
        "--quality-control-results",
        help="qc_results.jsonl; if given, only tier-A conversations are used",
    )
    sp.add_argument(
        "--styles",
        nargs="+",
        default=QUESTION_ANSWERING_STYLES,
        choices=QUESTION_ANSWERING_STYLES,
        help="QA formats to build",
    )
    sp.add_argument("--generator-model", default="gpt-4o-mini", help="QA generator model")

    sp = add_command(
        "build-state-access-data",
        command_build_state_access_data,
        "Rewrite assistant replies with the user's own state, no state, or another user's state",
    )
    add_conversation_args(sp)
    sp.add_argument(
        "--output-dir",
        default=str(ROOT / "output" / "state_access"),
        help="Where the teacher replies and the three matched training files go",
    )
    sp.add_argument("--teacher-model", default="gpt-6-luna", help="Teacher model")

    return p


def main(argv: Iterable[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    asyncio.run(args.func(args))


if __name__ == "__main__":
    main()
