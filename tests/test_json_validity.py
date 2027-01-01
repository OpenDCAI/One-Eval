import json

import pytest

from one_eval.metrics.common.general import compute_json_validity


@pytest.mark.parametrize(
    "value",
    [
        {"answer": "Here is the code: ```python\nprint(42)\n```"},
        ["```json {} ```"],
        "an example with [] inside",
    ],
)
def test_json_extraction_preserves_complete_predictions(value):
    prediction = json.dumps(value)
    strict = compute_json_validity([prediction], [])
    relaxed = compute_json_validity([prediction], [], allow_extraction=True)

    assert relaxed["details"] == [1.0]
    assert relaxed["artifacts"]["items"] == strict["artifacts"]["items"]


def test_json_extraction_preserves_wrapped_predictions():
    predictions = ['Here is [invalid] then {"result": 1}.', "```json\n[2]\n```", "missing"]
    assert compute_json_validity(predictions, [])["details"] == [0.0, 0.0, 0.0]
    relaxed = compute_json_validity(predictions, [], allow_extraction=True)
    assert relaxed["details"] == [1.0, 1.0, 0.0]
    items = relaxed["artifacts"]["items"]
    assert [item["candidate"] for item in items] == ['{"result": 1}', "[2]", "missing"]
    assert [item["extracted"] for item in items] == [True, True, False]
