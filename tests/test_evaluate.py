import numpy as np

from kepler_exoplanet_hunter.evaluate import select_error_indices


def test_select_error_indices_ranks_worst_mistakes_first():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.65, 0.92, 0.10, 0.40, 0.08, 0.85])

    fp_idx, fn_idx = select_error_indices(y_true, y_prob, threshold=0.5, max_examples=2)
    assert fp_idx.tolist() == [1, 0]
    assert fn_idx.tolist() == [4, 3]


def test_select_error_indices_handles_perfect_predictions():
    y_true = np.array([0, 1])
    y_prob = np.array([0.1, 0.9])

    fp_idx, fn_idx = select_error_indices(y_true, y_prob, threshold=0.5)
    assert len(fp_idx) == 0 and len(fn_idx) == 0