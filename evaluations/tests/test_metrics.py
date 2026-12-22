import json
from types import SimpleNamespace

import pytest
from multibench.benchmarks.bigtom.run import _prepare_items, paired_accuracy
from multibench.benchmarks.prefeval.run import _paths, stage_accuracy

BIGTOM_ROW = (
    ["Noor is a barista. Noor wants oat milk. Noor fills a pitcher. Noor believes it is oat. "
     "A coworker swaps it."]
    + ["Noor sees the swap.", "Noor does not see the swap.", "", ""]
    + ["Belief question?", "Desire question?", "Action question?"]
    + ["Believes almond.", "", "Opens the fridge.", "Believes oat.", "", "Uses the pitcher."]
)  # fmt: skip


@pytest.mark.parametrize(
    ("task", "condition", "question", "answer"),
    [
        ("forward_belief", "true_belief", "Belief question?", "Believes almond."),
        ("forward_belief", "false_belief", "Belief question?", "Believes oat."),
        ("forward_action", "true_belief", "Action question?", "Opens the fridge."),
        ("forward_action", "false_belief", "Action question?", "Uses the pitcher."),
    ],
)
def test_bigtom_task_selects_question_and_answer(task, condition, question, answer):
    item = _prepare_items([BIGTOM_ROW], condition, "", 0, task)[0]
    assert (item["question"], item["true_answer"]) == (question, answer)
    assert "Noor believes it is oat." in item["story"]


def test_bigtom_can_omit_the_initial_belief():
    story = _prepare_items([BIGTOM_ROW], "true_belief", "", 0, initial_belief="omitted")[0]["story"]
    assert "believes" not in story
    assert story.endswith("A coworker swaps it. Noor sees the swap.")


def test_bigtom_requires_both_variants_correct():
    true_belief = [{"correct": True}, {"correct": True}, {"correct": False}]
    false_belief = [{"correct": True}, {"correct": False}, {"correct": True}]
    assert paired_accuracy(true_belief, false_belief) == pytest.approx(1 / 3)


def test_bigtom_rejects_unpaired_lengths():
    with pytest.raises(ValueError, match="same number"):
        paired_accuracy([{"correct": True}], [])


def test_prefeval_missing_judgments_cannot_count_as_success(tmp_path):
    args = SimpleNamespace(
        output_dir=str(tmp_path),
        pref_form="explicit",
        task="zero-shot",
        topic="synthetic",
        model="test",
        inter_turns=0,
    )
    _paths(args, "judged_results").write_text(
        json.dumps([{"evaluation_error_analysis": {"acknow": {"answer": "yes"}}}])
    )
    with pytest.raises(ValueError, match="Incomplete judge outputs"):
        stage_accuracy(args)
