"""Typed answers from any OpenAI-compatible server. The same class gives the JSON schema and validates the reply.

    python -m posttrain.client http://127.0.0.1:8100/v1     # needs a running server, see posttrain/serving.py
"""
from __future__ import annotations

import sys
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, model_validator

from posttrain.incidents import FAULTS, make_split, render

SYSTEM = "You diagnose server incidents."


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fault: Literal[tuple(FAULTS)]
    action: Literal[tuple(dict.fromkeys(a for a, _, _ in FAULTS.values()))]

    @model_validator(mode="after")
    def action_matches_fault(self) -> Diagnosis:
        """A JSON schema cannot easily express this rule, so it is checked after decoding."""
        if self.action != FAULTS[self.fault][0]:
            raise ValueError(f"{self.action} is not the action for {self.fault}")
        return self


RESPONSE_FORMAT = {"type": "json_schema",
                   "json_schema": {"name": "diagnosis", "strict": True, "schema": Diagnosis.model_json_schema()}}


def request_body(text: str, structured: bool, system: str = SYSTEM) -> dict:
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 64}
    return body | ({"response_format": RESPONSE_FORMAT} if structured else {})


def ask(client: OpenAI, text: str, structured: bool = True, model: str = "m") -> str:
    reply = client.chat.completions.create(model=model, **request_body(text, structured))
    return reply.choices[0].message.content or ""


if __name__ == "__main__":
    incident = make_split("val", 1)[0]
    answer = ask(OpenAI(base_url=sys.argv[1], api_key="not-used"), render(incident, "plain"))
    print(render(incident, "plain"), "\n\nModel:", Diagnosis.model_validate_json(answer), "\nTruth:", incident.answer)
