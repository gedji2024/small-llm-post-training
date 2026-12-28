import json

import numpy as np

from posttrain.baselines import fixed_rules
from posttrain.incidents import FAULTS, make_split, overlap, parse, render, reward
from posttrain.stats import bootstrap


def test_splits_are_reproducible_and_disjoint():
    train = make_split("sft", 400) + make_split("extra", 480)
    val, test = make_split("val", 200), make_split("test", 300)
    assert test == make_split("test", 300)
    assert overlap(train, val) == overlap(train, test) == overlap(val, test) == 0
    assert overlap(train, train[:5]) == 5  # the check itself can detect a leak


def test_prompt_never_contains_the_answer():
    for x in make_split("val", 100):
        for template in ("plain", "shifted"):
            assert not any(f in render(x, template) for f in FAULTS)


def test_reward_is_exact():
    x = make_split("val", 1)[0]
    assert reward(x.answer, x) == 1.0
    assert reward(json.dumps({"fault": x.fault, "action": "wrong"}), x) == 0.1
    assert reward("Sure! " + x.answer, x) == 0.0
    assert parse('{"fault": "a"}') is None and parse('{"fault": 1, "action": "b"}') is None and parse("[]") is None


def test_rules_return_known_faults():
    assert {fixed_rules(x) for x in make_split("val", 200)} <= set(FAULTS)


def test_bootstrap():
    a = np.array([[1, 1, 0, 1] * 25])
    mean, low, high = bootstrap(a, n=500)
    assert mean == 0.75 and low < 0.75 < high
    assert bootstrap(a, a, n=100) == (0.0, 0.0, 0.0)
