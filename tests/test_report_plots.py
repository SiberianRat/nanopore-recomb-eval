import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib", minversion="3.7")

from matplotlib.figure import Figure

from recomb_eval.report_plots import _design_values, _flow, _junction_rates, _overflow_start, _percent


def test_percent_preserves_zero_and_masks_undefined_rows():
    result = _percent([[0, 2], [0, 0]], [[4], [0]])
    np.testing.assert_allclose(result, [[0, 50], [np.nan, np.nan]], equal_nan=True)


def test_junction_rates_pool_eligible_reads_at_each_junction():
    samples = [
        {"junctions": [{"eligible": 2, "definite": 1, "possible": 2},
                       {"eligible": 0, "definite": 0, "possible": 0}]},
        {"junctions": [{"eligible": 8, "definite": 0, "possible": 0}]},
    ]
    pooled, individual = _junction_rates(samples)
    np.testing.assert_allclose(pooled[:, 0], [10, 20])
    np.testing.assert_allclose(individual[:, 0], [100, 0])
    assert np.isnan(pooled[:, 1:]).all()
    assert np.isnan(individual[:, 1:]).all()


def test_design_masks_distinguish_non_target_missing_and_measured_zero():
    samples = [{
        "targets": ["a", "c"],
        "designs": {"a": {"compatible": 0}, "b": {"compatible": 3}},
    }]
    values, targets = _design_values(samples, ["a", "b", "c"])
    np.testing.assert_array_equal(targets, [[True, False, True]])
    np.testing.assert_allclose(values, [[0, 3, np.nan]], equal_nan=True)


def test_flow_builds_both_panels_and_pools_transition_counts():
    fig = Figure()
    grid = fig.add_gridspec(1, 1)[0]
    _flow(fig, grid, [
        {"transitions": [["甲", "甲", 2], ["甲", "乙", 1]]},
        {"transitions": [["甲", "乙", 3]]},
    ])
    left, right = fig.axes[:2]
    assert left.get_ylim() == (0, 100)
    assert len(right.images) == 1
    assert [t.get_text() for t in right.texts] == ["2", "4", "0", "0"]


def test_overflow_start_uses_bin_edges():
    assert _overflow_start([50] * 15) == 1500
    assert _overflow_start([50.1] * 15) == 1520
