"""Two baselines without a language model. Both read the structured fields, not the text."""
from __future__ import annotations

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from posttrain.incidents import FAULTS, Incident

LOG_TO_FAULT = {log: fault for fault, (_, _, log) in FAULTS.items() if log and "CPU0" not in log}


def fixed_rules(x: Incident) -> str:
    """Hand-written thresholds. They were set by someone who knows the generator, so this is a very strong baseline."""
    for line in x.logs:
        if line in LOG_TO_FAULT:
            return LOG_TO_FAULT[line]
    m = x.metrics
    checks = [("power_supply_failure", m["psu_ok_count"] < 2), ("network_packet_loss", m["packet_loss_pct"] > 1.2),
              ("cooling_fan_failure", m["fan_rpm"] < 5400), ("room_cooling_failure", m["fan_rpm"] > 7200),
              ("certificate_expired", m["error_rate_pct"] > 14.2),
              ("memory_leak", m["mem_used_pct"] > 67 and m["error_rate_pct"] > 1),
              ("database_connections_exhausted", m["db_conn_used_pct"] > 53 and m["error_rate_pct"] > 1),
              ("disk_full", m["disk_used_pct"] > 71 and m["error_rate_pct"] > 1),
              ("cpu_saturation", m["cpu_util_pct"] > 58)]
    return next((fault for fault, hit in checks if hit), "no_fault")


def features(x: Incident) -> dict[str, float]:
    return x.metrics | {line: 1.0 for line in x.logs}


def logistic_regression(train: list[Incident], test: list[Incident]) -> list[str]:
    """Classical supervised baseline, trained on exactly the labelled incidents given to the language model."""
    clf = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit([features(x) for x in train], [x.fault for x in train])
    return [str(f) for f in clf.predict([features(x) for x in test])]
