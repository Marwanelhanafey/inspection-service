import numpy as np

from inspection.analysis import Prediction, worst_cases
from inspection.report import results_markdown


def _p(name: str, score: float, gt: int) -> Prediction:
    return Prediction(name, score, int(score >= 0.5), gt, np.zeros((4, 4)))


def test_worst_cases_picks_only_mistakes_in_the_right_order():
    preds = [
        _p("good_ok", 0.1, 0),
        _p("good_fp_mild", 0.6, 0),
        _p("good_fp_bad", 0.9, 0),
        _p("bad_ok", 0.8, 1),
        _p("bad_fn_mild", 0.4, 1),
        _p("bad_fn_bad", 0.05, 1),
    ]
    w = worst_cases(preds, k=5)
    assert [p.image_path for p in w["false_positive"]] == ["good_fp_bad", "good_fp_mild"]
    assert [p.image_path for p in w["false_negative"]] == ["bad_fn_bad", "bad_fn_mild"]


def test_results_markdown_has_one_row_per_category_and_a_mean():
    md = results_markdown(
        {
            "bottle": {"test_image_AUROC": 1.0, "fit_seconds": 12.0},
            "carpet": {"test_image_AUROC": 0.9, "fit_seconds": 30.0},
        }
    )
    lines = md.strip().splitlines()
    assert lines[2].startswith("| bottle | 1.000")
    assert lines[3].startswith("| carpet | 0.900")
    assert lines[4].startswith("| **mean** | 0.950")
    assert "| – |" in lines[2]  # missing metric shows a dash, not a crash
