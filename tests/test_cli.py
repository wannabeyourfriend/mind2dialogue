from __future__ import annotations

import json

import pytest

import mind2dialogue
import user_simulator.data as data
from tests.fakes import FakeLLM

PERSONA = {
    "persona_id": "p_1",
    "summary": "An engineer comparing designs.",
    "refined_summary": "A civil engineer who compares designs before committing.",
    "behavioral_metadata": {"tone_pref": "neutral"},
}


@pytest.fixture
def profiles(tmp_path):
    path = tmp_path / "profiles.jsonl"
    path.write_text(json.dumps(PERSONA) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def cli_llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(data, "LLM", lambda **kwargs: llm)
    return llm


def _generate(tmp_path, profiles, *extra):
    prompts = tmp_path / "prompts.jsonl"
    seed = {"persona_id": "p_1", "prompt_id": "src/1", "rewritten": "Which design is safer?"}
    prompts.write_text(json.dumps(seed) + "\n", encoding="utf-8")
    mind2dialogue.main(
        [
            "generate-conversations",
            "--profiles",
            str(profiles),
            "--prompts-jsonl",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
            "--ablation",
            "no_state",
            "--max-turns",
            "1",
            *extra,
        ]
    )


def test_generate_conversations_writes_conversation_and_training_record(
    tmp_path, profiles, cli_llm
):
    cli_llm.queue("chat", "The second design is safer.")
    _generate(tmp_path, profiles)

    session = json.loads((tmp_path / "out/conversations/no_state/p_1/src_1.json").read_text())
    assert session["profile_summary"] == PERSONA["refined_summary"]
    line = (tmp_path / "out/training_data/train_no_state.jsonl").read_text()
    assert [m["role"] for m in json.loads(line)["messages"]] == ["system", "user", "assistant"]


def test_generate_conversations_skips_finished_rollouts(tmp_path, profiles, cli_llm):
    cli_llm.queue("chat", "The second design is safer.")
    _generate(tmp_path, profiles)
    _generate(tmp_path, profiles)
    assert cli_llm.calls == 1


def test_failed_rollouts_exit_with_an_error(tmp_path, profiles, cli_llm):
    with pytest.raises(SystemExit, match="1 of 1 rollouts failed"):
        _generate(tmp_path, profiles)


def test_unknown_persona_is_rejected(tmp_path, profiles, cli_llm):
    with pytest.raises(SystemExit, match="p_missing"):
        _generate(tmp_path, profiles, "--persona-ids", "p_missing")


def test_new_scenarios_are_cached_in_the_output_directory(tmp_path, profiles, cli_llm):
    released = set(mind2dialogue.SCENARIOS_DIR.iterdir())
    scenario = {"initial_prompt": "How should I plan the review?", "category": "planning"}
    cli_llm.queue("chat", json.dumps({"scenarios": [scenario]}))
    cli_llm.queue("chat", "Start with the load assumptions.")
    out = tmp_path / "out"
    mind2dialogue.main(
        [
            "generate-scenarios",
            "--constructor",
            "affective",
            "--profiles",
            str(profiles),
            "--output-dir",
            str(out),
            "--max-turns",
            "1",
        ]
    )

    cached = json.loads((out / "scenarios/p_1__affective.json").read_text())
    assert cached[0]["scenario_id"] == "affective_p_1_scenario_0"
    assert (out / "conversations/deep_full/p_1/affective_p_1_scenario_0.json").exists()
    assert set(mind2dialogue.SCENARIOS_DIR.iterdir()) == released


def test_read_jsonl_reports_the_malformed_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"a": 1}\n{"a": \n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        data.read_jsonl(path)


def test_llm_requires_an_api_key(monkeypatch):
    monkeypatch.setattr(data, "API_KEY", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        data.LLM()


@pytest.mark.parametrize("country", ["us", "cn", "de", "in", "jp"])
def test_released_profiles_load(country):
    path = mind2dialogue.DEFAULT_PROFILES.with_name(f"summary_refined_profiles_{country}.jsonl")
    personas = data.load_personas(path)
    assert personas and all(p.refined_summary and p.behavioral_metadata for p in personas)
