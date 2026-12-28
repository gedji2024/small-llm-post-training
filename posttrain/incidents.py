"""Synthetic server incidents with one exact answer. No real infrastructure data is used.

Fault values, log lines and actions are adapted from the author's ops-agent project (MIT):
https://github.com/gedji2024/ops-agent. This version adds weak symptoms, missing logs and
distractors, so that reading one keyword is not enough.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

NORMAL = {  # metric: (mean, noise)
    "cpu_util_pct": (42, 4), "cpu_temp_c": (58, 1.5), "inlet_temp_c": (22, 0.4), "fan_rpm": (6200, 120),
    "mem_used_pct": (55, 2), "disk_used_pct": (61, 1.5), "packet_loss_pct": (0.2, 0.1), "psu_ok_count": (2, 0),
    "error_rate_pct": (0.3, 0.1), "db_conn_used_pct": (35, 4),
}
FAULTS: dict[str, tuple[str, dict[str, float], str]] = {  # fault: (action, {metric: worst value}, log line)
    "cooling_fan_failure": ("drain_host", {"fan_rpm": 1400, "cpu_temp_c": 93},
                            "WARN kernel: CPU0 temperature above threshold, clock throttled"),
    "room_cooling_failure": ("page_facilities", {"fan_rpm": 11500, "cpu_temp_c": 88, "inlet_temp_c": 36},
                             "WARN kernel: CPU0 temperature above threshold, clock throttled"),
    "disk_full": ("rotate_logs", {"disk_used_pct": 99.8, "error_rate_pct": 14},
                  "ERROR write failed: No space left on device"),
    "memory_leak": ("restart_service", {"mem_used_pct": 98, "error_rate_pct": 6},
                    "ERROR kernel: Out of memory: Killed process 4121 (api-worker)"),
    "network_packet_loss": ("reroute_traffic", {"packet_loss_pct": 7.5, "error_rate_pct": 5},
                            "WARN tcp: retransmission rate high"),
    "power_supply_failure": ("page_facilities", {"psu_ok_count": 1}, "WARN bmc: power supply redundancy lost"),
    "certificate_expired": ("rotate_certificate", {"error_rate_pct": 48},
                            "ERROR tls: handshake failed: certificate has expired"),
    "cpu_saturation": ("scale_out", {"cpu_util_pct": 99, "cpu_temp_c": 71}, "WARN http: request queue length 412"),
    "database_connections_exhausted": ("restart_service", {"db_conn_used_pct": 100, "error_rate_pct": 9},
                                       "ERROR db: timeout acquiring connection from pool"),
    "no_fault": ("no_action", {}, ""),
}
DISTRACTORS = {"cpu_util_pct": 99, "mem_used_pct": 98, "disk_used_pct": 99.8, "db_conn_used_pct": 100,
               "inlet_temp_c": 36}
ROUTINE = ["INFO healthcheck ok", "INFO cron job rotate-metrics finished", "INFO config reload: no change",
           "WARN slow request 812 ms (single occurrence)", "INFO user session cleanup done"]
WORDS = {  # wording used only by the shifted template
    "cpu_util_pct": "processor load {v}%", "cpu_temp_c": "processor temperature {v} degrees",
    "inlet_temp_c": "intake air {v} degrees", "fan_rpm": "fans turning at {v} rpm",
    "mem_used_pct": "RAM {v}% full", "disk_used_pct": "storage {v}% full", "packet_loss_pct": "{v}% of packets lost",
    "psu_ok_count": "{v} healthy power supplies", "error_rate_pct": "{v}% of requests failing",
    "db_conn_used_pct": "database pool {v}% in use"}


@dataclass(frozen=True)
class Incident:
    host: str
    fault: str
    metrics: dict[str, float]
    logs: tuple[str, ...]

    @property
    def answer(self) -> str:
        return json.dumps({"fault": self.fault, "action": FAULTS[self.fault][0]})


def make_incident(rng: np.random.Generator) -> Incident:
    fault = str(rng.choice(list(FAULTS)))
    _, worst, log = FAULTS[fault]
    severity = rng.uniform(0.3, 1.0)
    distractor = str(rng.choice(list(DISTRACTORS))) if rng.random() < 0.5 else None
    metrics = {}
    for name, (mean, noise) in NORMAL.items():
        value = mean + rng.normal(0, noise)
        if name == "psu_ok_count":
            value = worst.get(name, mean)
        elif name in worst:
            value += severity * (worst[name] - mean)
        elif name == distractor:  # a mild, harmless drift
            value += rng.uniform(0.1, 0.3) * (DISTRACTORS[name] - mean)
        top = 100 if name.endswith("_pct") else 1e9
        decimals = 1 if name in ("inlet_temp_c", "packet_loss_pct", "error_rate_pct") else None
        metrics[name] = round(float(np.clip(value, 0, top)), decimals)
    logs = [str(x) for x in rng.choice(ROUTINE, 2, replace=False)]
    if log and rng.random() < 0.5:  # half of the faults leave no log line
        logs[int(rng.integers(2))] = log
    return Incident(f"r{rng.integers(1, 9)}-n{rng.integers(1, 30):02d}", fault, metrics, tuple(logs))


SPLIT_SEEDS = {"sft": 1, "extra": 2, "val": 3, "test": 4, "test2": 5}  # test2: second study, never used before


def make_split(name: str, n: int) -> list[Incident]:
    rng = np.random.default_rng([2026, SPLIT_SEEDS[name]])
    return [make_incident(rng) for _ in range(n)]


def render(x: Incident, template: str) -> str:
    """`plain` is used for training and test. `shifted` is never seen in training or validation."""
    if template == "plain":
        return (f"Host {x.host}\n" + "\n".join(f"{k}={v:g}" for k, v in x.metrics.items())
                + "\nlogs:\n" + "\n".join(x.logs) + "\nDiagnose. Answer in JSON with fault and action.")
    if template == "shifted":
        facts = [WORDS[k].format(v=f"{v:g}") for k, v in reversed(x.metrics.items())]
        return (f"Recent messages on machine {x.host}: {' / '.join(x.logs)}. Current state: {', '.join(facts)}. "
                "What is wrong and what should we do? Reply as JSON (fault, action).")
    raise ValueError(template)


def parse(text: str) -> tuple[str, str] | None:
    """Return (fault, action) if the whole text is a JSON object with exactly these two text fields."""
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(d, dict) and set(d) == {"fault", "action"} and all(isinstance(v, str) for v in d.values()):
        return d["fault"], d["action"]
    return None


def reward(text: str, x: Incident) -> float:
    """Exact and checkable: 0 = invalid JSON, 0.1 = valid but wrong, 1 = fault and action both right."""
    got = parse(text)
    return 0.0 if got is None else 1.0 if got == (x.fault, FAULTS[x.fault][0]) else 0.1


def overlap(a: list[Incident], b: list[Incident]) -> int:
    """Number of incidents of `b` whose full metrics or prompt also appear in `a`."""
    seen = {tuple(x.metrics.values()) for x in a} | {render(x, "plain") for x in a}
    return sum(tuple(x.metrics.values()) in seen or render(x, "plain") in seen for x in b)
