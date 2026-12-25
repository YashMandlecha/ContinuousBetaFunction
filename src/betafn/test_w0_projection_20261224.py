"""Raw flow-log conventions of the physical projection and the clover scale scenario."""
import json
from pathlib import Path

import numpy as np
import pytest

from betafn.provisional_scale import parse_energy_history

# physical_point_projection/ holds collaboration data and is git-ignored.
B = pytest.importorskip('betafn.physical_point_projection.build_projection')

HERE = Path(__file__).resolve().parent


def _log(prefix, P_pair, F_pair, clover=(0.01, 0.012)):
    header = 'nx 8\nny 8\nnz 8\nnt 16\n'
    if prefix == 'performWFlowQuda:':
        header += 'performWFlowQuda: flow t, Energy_t, Energy_s, Plaq_t, Plaq_s, Rect_t, Rect_s, charge\n'
    rows = [f'{prefix} {t:.3f} {clover[0]} {clover[1]} {P_pair[0]} {P_pair[1]} {F_pair[0]} {F_pair[1]} 0.1'
            for t in np.arange(0.0, 2.0, 0.25)]
    return header + '\n'.join(rows)


def test_milc_and_quda_logs_give_the_same_symanzik_energy():
    # MILC GFLOW: average Re Tr per plaquette/rectangle (-> 3); QUDA: per loop (-> 1).
    P, F = (2.999, 2.998), (2.996, 2.995)
    tau_m, Es_m, Ec_m, g_m = B.parse_history(_log('GFLOW:', P, F))
    tau_q, Es_q, Ec_q, g_q = B.parse_history(_log('performWFlowQuda:', tuple(x / 3 for x in P),
                                                  tuple(x / 3 for x in F)))
    expected = 10 * (6 - sum(P)) - (6 - sum(F))  # E_s = 5/3 E_p - 1/6 E_r
    np.testing.assert_allclose(Es_m, expected, rtol=1e-12)
    np.testing.assert_allclose(Es_q, expected, rtol=1e-12)
    np.testing.assert_allclose(Ec_m, 0.022)
    assert g_m == g_q == (8, 8, 8, 16)


def test_trace_columns_are_never_read_as_energies():
    log = _log('GFLOW:', (2.999, 2.998), (2.996, 2.995))
    with pytest.raises(ValueError, match='loop traces'):
        parse_energy_history(log, observable='s')
    with pytest.raises(ValueError, match='trace convention'):
        B.parse_history(_log('GFLOW:', (0.001, 0.001), (0.002, 0.002)))  # energies where traces belong
    np.testing.assert_allclose(parse_energy_history(log, observable='c')[1], 0.022)


def test_clover_scenario_is_declared_and_loadable():
    folder = HERE / 'physical_point_projection' / 'scenarios' / 'clover_w0'
    if not (folder / 'physical-channels.json').is_file():
        pytest.skip('scenario not built (run physical_point_projection/build_projection.py)')
    meta = json.loads((folder / 'physical-channels.json').read_text())
    assert meta['spacing_convention'] == {'flow': 'symanzik', 'observable': 'c', 'tree_level_correction': True}
    report = json.loads((HERE / 'physical_point_projection' / 'build_report.json').read_text())
    assert report['rebuilt_reproduces_original'] is True
    assert report['clover_scenario_digests']['npz'] == B.sha256(folder / 'physical-channels.npz')
    with np.load(folder / 'physical-channels.npz') as d:
        assert np.linalg.eigvalsh(d['covariance']).min() > 0
