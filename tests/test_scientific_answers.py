import pytest

from one_eval.metrics.common.general import compute_numerical_match
from one_eval.utils.extractor import AnswerExtractor


@pytest.mark.parametrize(
    ("prediction", "expected", "exponent"),
    [
        ("1e3", "1000", "3"),
        ("The cost is -2.5E+2 units", "-250", "2"),
        ("0.6 was too high. #### 4e-3", "0.004", "-3"),
        ("Final estimate: .75E1", "7.5", "1"),
    ],
)
def test_scientific_notation_is_one_number(prediction, expected, exponent):
    result = compute_numerical_match([prediction, prediction], [expected, exponent])
    assert result["details"] == [1.0, 0.0]
    assert result["artifacts"]["pred_vals"] == [float(expected)] * 2


def test_later_number_still_takes_precedence():
    extractor = AnswerExtractor()
    assert extractor.extract_answer("Tried 1e6, revised to 1,234") == "1234"
