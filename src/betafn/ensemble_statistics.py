"""Processing diagnostics for ensembles on disk that the analysis does NOT use.

Used only by the notebook's ensemble-statistics figure (unused volumes drawn
hollow). The unused ensembles are processed with the analysis's own
``AnalysisConfig`` (same estimator, lag rule, time window, normalization) on a
separate, throw-away BetaFunction object, one (coupling, volume) at a time.
Only the per-ensemble diagnostics dictionaries are returned.

The side runs always use the cheap tree-level normalization ('tln'). The
plotted diagnostics are computed while averaging the raw measurement
histories, before any normalization divides the averaged energies. They
are therefore identical for every correction, and a one-loop correction
would only start long lattice momentum sums for ensembles the analysis
does not use (checked against the one-loop production diagnostics).

Nothing of the analysis is touched: the main object, its data and its gvar
store are not used, and the global gvar factory that processing switches is
restored exactly afterwards (checked). Cross-ensemble autocorrelation pooling
is switched off for these side runs; it rescales variances after estimation
and does not change the plotted quantities (configuration count, tau_int,
lag bandwidth).
"""
from __future__ import annotations

import dataclasses
import gc
import re

import gvar as gv

_STANDARD_BOX = re.compile(r'^l(\d+)l\1l\1t(\d+)$')


def _standard_box(volume: str) -> bool:
    """L^3 x 2L boxes only; e.g. the alternative l48...t98 streams are not plotted."""
    match = _STANDARD_BOX.match(volume)
    return bool(match) and int(match.group(2)) == 2 * int(match.group(1))


def unused_ensembles(data_path, flow, couplings, selected_volumes, masses_by_coupling):
    """(coupling, volume, mass) on disk for the analysed couplings but outside the selection.

    Only standard L^3 x 2L boxes and the masses the analysis uses at that
    coupling (finite masses at strong coupling, m=0 at weak coupling).
    """
    from .setup import SetupBetaFunction
    found = SetupBetaFunction.discover_dataset(data_path, flows=[flow])
    rows = []
    for coupling in couplings:
        for volume, masses in sorted(found.get(coupling, {}).items()):
            if volume in selected_volumes.get(coupling, ()) or not _standard_box(volume):
                continue
            for mass in masses_by_coupling[coupling]:
                if flow in masses.get(mass, ()):
                    rows.append((coupling, volume, mass))
    return rows


def unused_ensemble_diagnostics(config, ensembles, *, factory, verbosity=0):
    """Diagnostics rows for ``ensembles``, processed exactly as ``config`` processes its own.

    ``factory()`` must return a fresh, empty BetaFunction (e.g.
    ``lambda: betafn.BetaFunction(nf=4)``). Returns ``(rows, problems)``;
    ``problems`` maps an ensemble to the reason it has no diagnostics
    (empty file or a processing error), so nothing is dropped silently.
    """
    wanted = {tuple(item) for item in ensembles}
    groups: dict[tuple[str, str], None] = {}
    for coupling, volume, _ in ensembles:
        groups.setdefault((coupling, volume), None)
    options = dict(config.autocorrelation_options or {})
    if options.get('autocorrelation_pooling', 'none') != 'none':
        options['autocorrelation_pooling'] = 'none'
    saved_factory, depth = gv.gvar, len(gv._GVAR_LIST)
    rows, problems = [], {}
    try:
        for coupling, volume in groups:
            side = factory()
            side_config = dataclasses.replace(
                config, couplings=(coupling,), volumes={coupling: (volume,)},
                autocorrelation_options=options, verbosity=verbosity,
                correction='tln', one_loop_options=None)
            try:
                side.run_processing(side_config)
            except Exception as error:  # report, never hide
                for key in wanted:
                    if key[:2] == (coupling, volume):
                        problems[key] = f'{type(error).__name__}: {error}'
            else:
                done = set()
                for ensemble, diagnostics in side.covariance_estimator_diagnostics.items():
                    key = (ensemble.coupling, ensemble.volume, ensemble.mass)
                    if key in wanted:
                        rows.append({'coupling': key[0], 'volume': key[1], 'mass': key[2],
                                     **diagnostics})
                        done.add(key)
                for ensemble, reason in side.skipped_ensembles.items():
                    key = (ensemble.coupling, ensemble.volume, ensemble.mass)
                    if key in wanted:
                        problems[key] = f'skipped: {reason}'
                for key in wanted:
                    if key[:2] == (coupling, volume) and key not in done and key not in problems:
                        problems[key] = 'no covariance diagnostics produced'
            del side
            gc.collect()
    finally:
        while len(gv._GVAR_LIST) > depth:
            gv.restore_gvar()
        if gv.gvar is not saved_factory:
            raise RuntimeError('The global gvar factory could not be restored after the side processing')
    return rows, problems
