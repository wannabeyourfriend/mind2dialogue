from __future__ import annotations

import json

import pytest

import mind2dialogue
import user_simulator.data as data
from tests.fakes import FakeLLM
from user_simulator.state_access import (
    STATE_SOURCES,
    build_requests,
    pair_with_other_users,
    state_at_turn,
)


def _session(n: int, user_turns: int = 4) -> dict:
    conversation = []
    for turn in range(user_turns):
        conversation.append({"role": "user", "content": f"user {n} message {turn}. " * 12})
        conversation.append({"role": "assistant", "content": f"original reply {turn}. " * 12})
    return {
        "persona_id": f"p_{n}",
        "prompt_id": f"seed_{n}",
        "conversation": conversation,
        "user_state_trajectory": [
            {"turn": t, "user_state": f"state of p_{n} at {t}"} for t in range(1, user_turns)
        ],
        "num_turns": user_turns,
        "ablation": "full",
        "profile_summary": f"Profile of p_{n}.",
        "behavioral_metadata": {"tone_pref": "neutral"},
    }


def test_settings_differ_only_in_the_state_slot():
    sessions = [_session(1), _session(2)]
    requests = [r for r in build_requests(sessions) if r["persona_id"] == "p_1" and r["turn"] == 2]
    prompts = {r["state_source"]: r["prompt"] for r in requests}
    assert "state of p_1 at 2" in prompts["own"]
    assert "state of p_2 at 2" in prompts["other"]
    masked = {
        prompts["own"].replace("state of p_1 at 2", "<state>"),
        prompts["none"].replace("Not available.\n</current", "<state>\n</current"),
        prompts["other"].replace("state of p_2 at 2", "<state>"),
    }
    assert len(masked) == 1
    assert "message 3" not in masked.pop()


def test_opening_message_uses_the_initial_state():
    state = state_at_turn(_session(1), 0)
    assert state.startswith("# User State Report")
    assert "new session" in state


def test_partners_belong_to_other_personas():
    sessions = [_session(n) for n in (1, 1, 2, 2, 3)]
    for session, partner in zip(sessions, pair_with_other_users(sessions)):
        assert session["persona_id"] != partner["persona_id"]
    with pytest.raises(ValueError, match="more than half"):
        pair_with_other_users([_session(1), _session(1), _session(2)])


def _run(tmp_path, monkeypatch, llm, sessions):
    monkeypatch.setattr(data, "LLM", lambda **kwargs: llm)
    profiles = tmp_path / "profiles.jsonl"
    conversations = tmp_path / "conversations"
    conversations.mkdir(exist_ok=True)
    rows = []
    for s in sessions:
        rows.append({"persona_id": s["persona_id"], "refined_summary": s["profile_summary"]})
        (conversations / f"{s['persona_id']}.json").write_text(json.dumps(s), encoding="utf-8")
    profiles.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    mind2dialogue.main(
        [
            "build-state-access-data",
            "--conversations-dir",
            str(conversations),
            "--profiles-jsonl",
            str(profiles),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ]
    )
    return {
        source: data.read_jsonl(tmp_path / "out" / f"train_{source}_state.jsonl")
        for source in STATE_SOURCES
    }


def test_command_writes_matched_training_files_and_resumes(tmp_path, monkeypatch):
    sessions = [_session(1), _session(2), _session(3, user_turns=2)]
    llm = FakeLLM()
    for i in range(20):
        llm.queue("chat", f"teacher reply {i}")
    with pytest.raises(SystemExit, match="4 of 24 teacher replies failed"):
        _run(tmp_path, monkeypatch, llm, sessions)

    for i in range(20, 24):
        llm.queue("chat", f"teacher reply {i}")
    examples = _run(tmp_path, monkeypatch, llm, sessions)
    assert llm.calls == 24
    assert {len(rows) for rows in examples.values()} == {2}
    for rows in zip(*examples.values()):
        assert len({r["metadata"]["persona_id"] for r in rows}) == 1
        fixed = {json.dumps([m for m in r["messages"] if m["role"] != "assistant"]) for r in rows}
        assert len(fixed) == 1
        replies = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
        assert len(set(replies)) == 12
    assert "state of p_" not in json.dumps(examples)
