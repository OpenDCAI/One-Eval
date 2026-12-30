import math

import pytest

from one_eval.metrics.common.text_gen import compute_bleu


@pytest.mark.parametrize("reverse", [False, True])
def test_missing_bleu_reference_does_not_shorten_the_corpus(reverse):
    preds = ["red hair goes here", "one two three four"]
    refs = [
        ["red hair goes here", "red hair"],
        "one two three four five six seven eight nine ten eleven twelve",
    ]
    if reverse:
        preds.reverse()
        refs.reverse()

    result = compute_bleu(preds, refs)

    # All n-grams match, so only the brevity penalty should affect BLEU.
    assert result["artifacts"]["sys_len"] == 8
    assert result["artifacts"]["ref_len"] == 16
    assert result["artifacts"]["bp"] == pytest.approx(math.exp(-1))
    assert result["score"] == pytest.approx(math.exp(-1))


def test_explicit_empty_reference_still_participates_in_bleu():
    preds = ["red hair goes here", "one two three four"]
    refs = [
        ["red hair goes here", "red hair"],
        ["one two three four five six seven eight nine ten eleven twelve", ""],
    ]

    result = compute_bleu(preds, refs)

    assert result["artifacts"]["ref_len"] == 4
    assert result["score"] == pytest.approx(1.0)
