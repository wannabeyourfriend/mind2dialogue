import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))

import train_peft

INSTRUCTION, RESPONSE = [1, 2], [1, 3]
CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


def test_only_assistant_tokens_are_supervised():
    ids = (
        [9, 9] + INSTRUCTION + [10, 11] + RESPONSE + [20, 21] + INSTRUCTION + [12] + RESPONSE + [22]
    )
    labels = train_peft.build_labels(ids, RESPONSE, INSTRUCTION)
    assert [label for label in labels if label != train_peft.IGNORE_INDEX] == [20, 21, 22]
    assert all(label in (train_peft.IGNORE_INDEX, i) for label, i in zip(labels, ids))


def test_truncation_keeps_the_answer_of_single_answer_rows():
    ids = list(range(2000))
    single = train_peft.truncate(ids, 1000, n_assistant=1)
    assert len(single) == 1000
    assert single[:512] == ids[:512] and single[-488:] == ids[-488:]
    assert train_peft.truncate(ids, 1000, n_assistant=2) == ids[:1000]
    assert train_peft.truncate(ids, 3000, n_assistant=1) == ids


def test_warmup_matches_the_study_schedule():
    cfg = {"batch_size": 1, "grad_accum": 8, "warmup_ratio": 0.03, "epochs": 2}
    assert train_peft.warmup_steps(679, cfg) == 6


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_released_configs_share_the_lora_recipe(path):
    cfg = yaml.safe_load(path.read_text())
    assert cfg["run_name"] == path.stem
    assert cfg["lora"] == {"r": 64, "alpha": 64, "dropout": 0.0}
    assert (cfg["lr"], cfg["batch_size"], cfg["grad_accum"]) == (2e-4, 1, 8)
    assert not cfg["model"].startswith("/")
