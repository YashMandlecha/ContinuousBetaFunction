"""Unused-volume statistics: plot variant and the side-processing helper."""
from contextlib import contextmanager
from collections import namedtuple
import dataclasses

import gvar as gv
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from betafn import ensemble_statistics as es
from betafn import presentation_plots as presentation


class _Slides:
    def __init__(self, root):
        self.root, self.dpi, self.saved = root, 60, []

    @contextmanager
    def style(self):
        with mpl.rc_context():
            yield

    def save(self, fig, name, **_):
        self.saved.append(name)
        plt.close(fig)


def _row(coupling, volume, mass, rng):
    return dict(coupling=coupling, volume=volume, mass=mass,
                n_configurations=int(rng.integers(100, 900)), tau_int_max=rng.uniform(2, 9),
                tau_int_median=rng.uniform(1, 3), bandwidth=int(rng.integers(3, 30)))


def test_unused_rows_add_hollow_variant_and_flagged_csv(tmp_path):
    rng = np.random.default_rng(0)
    used = [_row('7p00', 'l20l20l20t40', m, rng) for m in ('0p001', '0p005')]
    used += [_row('8p00', 'l32l32l32t64', '0p00', rng)]
    unused = [_row('7p00', 'l16l16l16t32', m, rng) for m in ('0p001', '0p005')]
    slides = _Slides(tmp_path)
    presentation.statistics(slides, used, processing_window=(2, 6), unused_rows=unused)
    assert slides.saved == ['ensemble_statistics_all_volumes', 'autocorrelation_and_bandwidth_all_volumes']
    table = pd.read_csv(tmp_path / 'statistics_source_all_volumes.csv')
    assert table.used_in_analysis.sum() == 3 and (~table.used_in_analysis).sum() == 2
    plain = _Slides(tmp_path)
    presentation.statistics(plain, used, processing_window=(2, 6))
    assert plain.saved == ['ensemble_statistics', 'autocorrelation_and_bandwidth']


def test_standard_boxes_only():
    assert es._standard_box('l16l16l16t32') and es._standard_box('l64l64l64t128')
    assert not es._standard_box('l48l48l48t98') and not es._standard_box('l40l40l40t90')


def test_side_processing_restores_gvar_factory_and_reports_failures():
    @dataclasses.dataclass(frozen=True)
    class Config:
        couplings: tuple = ()
        volumes: dict = dataclasses.field(default_factory=dict)
        autocorrelation_options: dict = dataclasses.field(default_factory=lambda: {'autocorrelation_pooling': 'hierarchical'})
        verbosity: int = 0
        correction: str = 'one-loop-normalization'
        one_loop_options: dict = dataclasses.field(default_factory=lambda: {'allow_compute': True})

    seen = []

    class Side:
        covariance_estimator_diagnostics = {}
        skipped_ensembles = {}

        def run_processing(self, config):
            gv.switch_gvar()          # what real processing does
            seen.append(config.autocorrelation_options['autocorrelation_pooling'])
            assert config.correction == 'tln' and config.one_loop_options is None
            if config.volumes['7p00'] == ('l16l16l16t32',):
                raise ValueError('broken file')
            key = namedtuple('Key', 'coupling volume mass')('7p00', config.volumes['7p00'][0], '0p001')
            self.covariance_estimator_diagnostics = {key: {'n_configurations': 10}}

    before = gv.gvar
    rows, problems = es.unused_ensemble_diagnostics(
        Config(), [('7p00', 'l16l16l16t32', '0p001'), ('7p00', 'l20l20l20t40', '0p001')], factory=Side)
    assert gv.gvar is before
    assert seen == ['none', 'none']
    assert rows == [{'coupling': '7p00', 'volume': 'l20l20l20t40', 'mass': '0p001', 'n_configurations': 10}]
    assert problems == {('7p00', 'l16l16l16t32', '0p001'): 'ValueError: broken file'}
