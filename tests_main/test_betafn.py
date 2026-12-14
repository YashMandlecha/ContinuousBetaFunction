import pickle

import gvar
import numpy as np
import pytest

from betafn import betafn
from betafn import setup


def test_perturbative_one_loop_matches_analytic_formula():
    model = setup.PerturbativeBetaFunction(nf=4, nc=3)
    x = np.array([0.5, 2.0, 8.0])
    b0 = 11 * 3 / 3 - 4 * (0.5 * 4) / 3
    expected = -b0 * x**2 / (4 * np.pi) ** 2
    np.testing.assert_allclose(model(x, loops=1), expected)


@pytest.mark.parametrize("nf,nc", [(-1, 3), (np.nan, 3), (4, 1)])
def test_perturbative_rejects_invalid_theory(nf, nc):
    with pytest.raises(setup.BetaFunctionException):
        setup.PerturbativeBetaFunction(nf=nf, nc=nc)


def test_five_point_log_derivative_has_correct_sign_and_accuracy():
    obj = setup.SetupBetaFunction(nf=4)
    times = np.linspace(1, 2, 101)
    # The physics convention is beta = -d(x)/d(log(t)).
    derivative = obj._dxdlogt(np.log(times), times)
    np.testing.assert_allclose(derivative, -1.0, rtol=1e-6)


@pytest.mark.parametrize("times", [[1, 2, 3, 4], [1, 2, 2, 4, 5], [0, 1, 2, 3, 4]])
def test_derivative_rejects_invalid_grids(times):
    obj = setup.SetupBetaFunction(nf=4)
    with pytest.raises(setup.BetaFunctionException):
        obj._dxdlogt(np.arange(len(times)), times)


def test_polynomial_factory_and_evaluation():
    fcn, prior, p0 = betafn.polynomial_interpolation(2, width=3)
    assert list(prior) == ["c0", "c1", "c2"]
    assert p0 == {"c0": 0.0, "c1": 0.0, "c2": 0.0}
    assert fcn(2.0, {"c0": [1], "c1": [2], "c2": [3]}) == 17
    with pytest.raises(setup.BetaFunctionException):
        betafn.polynomial_interpolation(2, width=0)


def test_kernel_model_is_symmetric_positive_definite():
    positions = np.linspace(0, 2, 6)
    distances = np.subtract.outer(positions, positions)
    empirical = 0.8 * np.exp(-0.5 * distances**2)
    np.fill_diagonal(empirical, 1)
    modeled, lengths, nugget = betafn._fit_correlation_model(empirical, [distances], n_scan=12)
    np.testing.assert_allclose(modeled, modeled.T)
    np.testing.assert_allclose(np.diag(modeled), 1)
    assert np.linalg.eigvalsh(modeled).min() > 0
    assert lengths[0] > 0
    assert nugget >= 1e-3


def test_correlated_weighted_fit_recovers_line_and_uncertainties():
    obj = betafn.BetaFunction(nf=4)
    x = np.linspace(0, 1, 8)
    y = gvar.gvar(2 + 3 * x, np.full(len(x), 0.1))

    def line(x_values, parameters):
        return parameters["a"][0] + parameters["b"][0] * x_values

    parameters, fit = obj._correlated_weighted_fit(
        x,
        y,
        line,
        gvar.evalcov(y),
        p0={"a": [0.0], "b": [0.0]},
    )
    assert parameters["a"][0].mean == pytest.approx(2)
    assert parameters["b"][0].mean == pytest.approx(3)
    assert parameters["a"][0].sdev > 0
    assert parameters["b"][0].sdev > 0
    assert fit.dof == 6


def test_dataset_catalog_scan_filter_and_mapping(tmp_path):
    names = [
        "7p00_l8l8l8t16_0p01_wilson.bin",
        "7p00_l8l8l8t16_0p01_symanzik.bin",
        "6p50_l10l10l10t20_0p00_wilson.bin",
        "ignore.bin",
    ]
    for name in names:
        (tmp_path / name).touch()
    catalog = setup.DatasetCatalog.scan(tmp_path, flows=["wilson"])
    assert len(catalog) == 2
    assert catalog.couplings == ["6p50", "7p00"]
    assert catalog.filter(couplings=["7p00"]).to_mapping() == {
        "7p00": {"l8l8l8t16": {"0p01": ["wilson"]}}
    }


def _raw_ensemble():
    times = [1, 2, 3, 4, 5, 6, 7]
    configs = np.arange(12, dtype=float)
    return {
        "flow_times": times,
        "Ep": [list(1 + 0.01 * configs + 0.1 * t) for t in times],
        "Es": [list(2 + 0.01 * configs + 0.1 * t) for t in times],
        "Ec": [list(3 + 0.01 * configs + 0.1 * t) for t in times],
        "Q": [list(np.zeros_like(configs)) for _ in times],
    }


def test_process_data_end_to_end(tmp_path):
    filename = "7p00_l8l8l8t16_0p01_wilson.bin"
    with (tmp_path / filename).open("wb") as stream:
        pickle.dump(_raw_ensemble(), stream)
    obj = setup.SetupBetaFunction(nf=4)
    obj.process_data(
        {"7p00": {"l8l8l8t16": {"0p01": ["wilson"]}}},
        path=str(tmp_path),
        correction="none",
    )
    output = obj.avg_data["7p00"]["l8l8l8t16"]["0p01"]["wilson"]
    assert output["flow_times"] == ["3.0", "4.0", "5.0"]
    assert set(output) == {"g2_p", "g2_s", "g2_c", "beta_p", "beta_s", "beta_c", "Q", "flow_times"}
    assert all(isinstance(value, gvar.GVar) for value in output["g2_p"].values())


def test_topological_filter_checks_history_alignment():
    obj = setup.SetupBetaFunction(nf=4)
    obj._window = setup.FlowWindow(minimum_q=-1, maximum_q=1)
    apply_filter = obj._apply_topological_filter({"Q": [[0], [0, 0]]})
    with pytest.raises(setup.BetaFunctionException):
        apply_filter([1])


def test_tln_uses_operator_specific_tables_after_energy_combination(tmp_path):
    """Lock the Contbetafn spp/spc/sps convention and TLN operation order."""
    volume = "l8l8l8t16"
    factors = {"p": 2.0, "c": 4.0, "s": 5.0}
    for observable, factor in factors.items():
        table = tmp_path / f"sp{observable}{volume}.tln"
        table.write_text(
            "\n".join(f"{time} {factor} 0 0" for time in range(1, 8)) + "\n",
            encoding="utf-8",
        )

    obj = setup.SetupBetaFunction(nf=4)
    obj._process_config = setup.ProcessConfig(
        correction="tln",
        tree_level_normalization_data_path=str(tmp_path),
    )
    obj.combine = {"s": {"p": 5.0 / 3.0, "s": -2.0 / 3.0}}
    times = np.arange(1.0, 8.0)
    processed = {
        "wilson": {
            "Ep": np.full(7, 3.0),
            "Ec": np.full(7, 7.0),
            "Es": np.full(7, 1.5),
        }
    }
    obj._combined_energies(processed, "wilson")

    np.testing.assert_allclose(processed["wilson"]["Es"], 4.0)
    for observable, factor in factors.items():
        norm = obj._norm(times, volume, "wilson", observable)
        np.testing.assert_allclose(norm, obj._coupling_norm * times**2 / factor)


def test_analysis_config_validation():
    interpolation = betafn.InterpolationSpec.polynomial(1)
    with pytest.raises(setup.BetaFunctionException):
        betafn.AnalysisConfig("data", interpolation, (1, 2), (1, 2, 0.1), cov_mode="bad")
    with pytest.raises(setup.BetaFunctionException):
        betafn.AnalysisConfig("data", interpolation, (1, 2), (1, 2, 0.1), shrink=True, alpha=2)
    with pytest.raises(setup.BetaFunctionException):
        betafn.AnalysisConfig("data", interpolation, (1, 2), (1, 2, 0.1), thin=0)


def test_autocorrelation_validation_and_white_noise_behavior():
    rng = np.random.default_rng(123)
    tau = setup.SetupBetaFunction.integrated_autocorrelation_time(rng.normal(size=20000))
    assert 0.5 <= tau < 0.65
    with pytest.raises(setup.BetaFunctionException):
        setup.SetupBetaFunction.integrated_autocorrelation_time([1, np.nan, 2])
