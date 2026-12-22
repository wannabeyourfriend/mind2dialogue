from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from user_simulator.ablation import AblationConfig
from user_simulator.data import LLM, Persona
from user_simulator.prompts import load_prompt, render
from user_simulator.quality_control import score_conversation
from user_simulator.simulator.rollout import _INITIAL_STATE, _guess_intent
from user_simulator.supervised_finetuning import build_training_instance

STATE_SOURCES = ("own", "none", "other")
REPLIES_PER_CONVERSATION = 4

_TMPL_TEACHER = load_prompt("assistant_state_access")


def state_at_turn(session: dict, turn: int) -> str | None:
    """Return the user's state when they sent message `turn`; 0 is the opening message."""
    if turn == 0:
        return _INITIAL_STATE.format(intent=_guess_intent(session["conversation"][0]["content"]))
    for step in session["user_state_trajectory"]:
        if step["turn"] == turn:
            return step["user_state"]
    return None


def pair_with_other_users(sessions: list[dict]) -> list[dict]:
    """Give every session a partner session from a different persona."""
    order = sorted(range(len(sessions)), key=lambda i: sessions[i]["persona_id"])
    shift = max(Counter(s["persona_id"] for s in sessions).values())
    if 2 * shift > len(sessions):
        raise ValueError(
            "One persona owns more than half of the conversations; add other personas."
        )
    partners: list[dict] = [{}] * len(sessions)
    for position, i in enumerate(order):
        partners[i] = sessions[order[(position + shift) % len(order)]]
    return partners


def teacher_prompt(session: dict, turn: int, state: str) -> str:
    """Render the teacher prompt for the reply to user message `turn`."""
    visible = session["conversation"][: 2 * turn + 1]
    return render(
        _TMPL_TEACHER,
        profile_summary=session["profile_summary"],
        behavior_metadata=json.dumps(session["behavioral_metadata"], indent=2, ensure_ascii=False),
        user_state=state,
        conversation_so_far="\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'].strip()}"
            for m in visible
        ),
    )


def build_requests(sessions: list[dict]) -> list[dict]:
    """List every teacher reply to generate; the settings differ only in the state slot."""
    requests = []
    for session, partner in zip(sessions, pair_with_other_users(sessions)):
        for turn in range(REPLIES_PER_CONVERSATION):
            states = {
                "own": state_at_turn(session, turn),
                "none": "Not available.",
                "other": state_at_turn(partner, turn) or state_at_turn(partner, 0),
            }
            for source in STATE_SOURCES:
                requests.append(
                    {
                        "persona_id": session["persona_id"],
                        "prompt_id": session["prompt_id"],
                        "turn": turn,
                        "state_source": source,
                        "prompt": teacher_prompt(session, turn, states[source]),
                    }
                )
    return requests


def reply_key(record: dict) -> tuple[str, str, int, str]:
    return record["persona_id"], record["prompt_id"], record["turn"], record["state_source"]


async def generate_reply(request: dict, llm: LLM) -> str:
    """Generate one teacher reply, with the same sampling seed in every setting."""
    digest = hashlib.md5(f"{request['prompt_id']}|{request['turn']}".encode()).hexdigest()
    reply = await llm.chat(
        [
            {"role": "system", "content": request["prompt"]},
            {"role": "user", "content": "Write your reply now."},
        ],
        temperature=0.7,
        max_tokens=1200,
        seed=int(digest[:8], 16),
    )
    if not reply.strip():
        raise ValueError("The teacher returned an empty reply")
    return reply


async def passes_checks(session: dict, persona: Persona | None) -> bool:
    return (await score_conversation(session, persona, None, skip_judges=True)).qc_pass


async def build_matched_examples(
    sessions: list[dict], replies: dict[tuple, str], personas: dict[str, Persona]
) -> dict[str, list[dict]]:
    """Build one training set per setting with the same conversations, user turns and order.

    A conversation is dropped from every setting if it fails a programmatic check in any of them.
    """
    examples: dict[str, list[dict]] = {source: [] for source in STATE_SOURCES}
    for session in sessions:
        rebuilt = {}
        for source in STATE_SOURCES:
            conversation = []
            for turn in range(REPLIES_PER_CONVERSATION):
                key = (session["persona_id"], session["prompt_id"], turn, source)
                conversation.append(session["conversation"][2 * turn])
                conversation.append({"role": "assistant", "content": replies[key]})
            rebuilt[source] = {
                "persona_id": session["persona_id"],
                "prompt_id": session["prompt_id"],
                "profile_summary": session["profile_summary"],
                "behavioral_metadata": session["behavioral_metadata"],
                "conversation": conversation,
                "num_turns": REPLIES_PER_CONVERSATION,
                "ablation": f"state_access_{source}",
            }
        persona = personas.get(session["persona_id"])
        if all([await passes_checks(s, persona) for s in rebuilt.values()]):
            for source, s in rebuilt.items():
                config = AblationConfig(name=s["ablation"])
                examples[source].append(build_training_instance(s, config))

    order = list(range(len(examples["own"])))
    random.Random(42).shuffle(order)
    return {source: [rows[i] for i in order] for source, rows in examples.items()}
