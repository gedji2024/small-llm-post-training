import pytest
from pydantic import ValidationError

from posttrain.client import RESPONSE_FORMAT, Diagnosis, request_body
from posttrain.incidents import FAULTS, make_split


def test_every_true_answer_is_valid():
    for x in make_split("val", 100):
        assert Diagnosis.model_validate_json(x.answer).fault == x.fault


@pytest.mark.parametrize("text", [
    "not json", '{"fault": "disk_full"}', '{"fault": "fire", "action": "rotate_logs"}',
    '{"fault": "disk_full", "action": "rotate_logs", "note": "x"}',
    '{"fault": "disk_full", "action": "scale_out"}'])  # the last one respects the schema but not the rule
def test_bad_answers_are_refused(text):
    with pytest.raises(ValidationError):
        Diagnosis.model_validate_json(text)


def test_schema_lists_all_faults_and_is_only_sent_when_asked():
    schema = RESPONSE_FORMAT["json_schema"]["schema"]
    assert schema["properties"]["fault"]["enum"] == list(FAULTS) and schema["additionalProperties"] is False
    assert "response_format" in request_body("x", True) and "response_format" not in request_body("x", False)
