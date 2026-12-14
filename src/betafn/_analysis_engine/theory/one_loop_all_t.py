"""Compatibility alias: this package moved to betafn._analysis_engine.theory.lattice_pt.one_loop (2026-11-01).

`betafn._analysis_engine.theory.one_loop_all_t` and its private submodules resolve to the same module objects as
`betafn._analysis_engine.theory.lattice_pt.one_loop`, so existing imports keep working. New code should use
`betafn._analysis_engine.theory.lattice_pt`."""
import importlib as _importlib
import pkgutil as _pkgutil
import sys as _sys

from betafn._analysis_engine.theory.lattice_pt import one_loop as _impl
from betafn._analysis_engine.theory.lattice_pt.one_loop import *  # noqa: F401,F403
from betafn._analysis_engine.theory.lattice_pt.one_loop import OneLoopAllT, OneLoopAllTError  # noqa: F401

for _m in _pkgutil.iter_modules(_impl.__path__):
    _sys.modules[f'{__name__}.{_m.name}'] = _importlib.import_module(f'{_impl.__name__}.{_m.name}')
    globals()[_m.name] = _sys.modules[f'{__name__}.{_m.name}']
