import json

import pytest

from one_eval.metrics.common.general import compute_set_f1
from one_eval.utils.extractor import extract_answer_set


@pytest.mark.parametrize("prefix", ["", "Final answer: ", "答案："])
def test_structured_answer_boundaries(prefix):
    entities = ["Portland, OR", "Acme, Inc."]
    prediction = prefix + json.dumps(entities)
    result = compute_set_f1([prediction], [entities])
    assert result["score"] == 1.0
    assert result["artifacts"]["tp"] == [["acme inc", "portland or"]]


def test_partial_entity_cannot_match_two_fragments():
    result = compute_set_f1(['["Portland", "OR"]'], [["Portland, OR"]])
    assert result["score"] == 0.0
    assert result["artifacts"]["fn"] == [["portland or"]]


def test_nested_collections_and_free_text():
    expected = {"portland or", "seattle"}
    assert extract_answer_set([["Portland, OR"], ("Seattle", None)]) == expected
    assert extract_answer_set("答案：1. Beijing\n2. Shanghai") == {"beijing", "shanghai"}
    assert extract_answer_set("Beijing，Shanghai") == {"beijing", "shanghai"}
