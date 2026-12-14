"""Keep toolkit class imports coherent after IPython module autoreloads.

IPython updates existing instances, but package re-exports and imports in
unchanged dependent modules can retain earlier class objects. Synchronize
those aliases after autoreload's pre-cell callback, before user code runs.
Scientific data are neither copied nor recomputed.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import sys
from types import ModuleType
from typing import Any


def _synchronize_types(*_args: Any, **_kwargs: Any) -> None:
    from IPython.extensions.autoreload import update_instances

    replacements: dict[type, type] = {}
    bindings: list[tuple[ModuleType, str, type]] = []
    classes: set[type] = set()
    for name, module in tuple(sys.modules.items()):
        if module is None or not (name == 'betafn._analysis_engine' or name.startswith('betafn._analysis_engine.')):
            continue
        for alias, value in tuple(vars(module).items()):
            if not isinstance(value, type) or not value.__module__.startswith('betafn._analysis_engine.'):
                continue
            origin = sys.modules.get(value.__module__)
            current = getattr(origin, value.__name__, None)
            if isinstance(current, type) and is_dataclass(current):
                classes.add(current)
            if (not isinstance(current, type) or current is value
                    or current.__qualname__ != value.__qualname__
                    or current.__module__ != value.__module__):
                continue
            bindings.append((module, alias, current))
            replacements[value] = current
    # Reuse IPython's own in-place instance upgrade, retaining object identity
    # and all GVar ancestry. Only toolkit dataclasses are eligible; in particular
    # enums and external-library objects are never migrated as dataclasses.
    for old, current in replacements.items():
        if is_dataclass(old) and is_dataclass(current):
            update_instances(old, current)
    for module, alias, current in bindings:
        setattr(module, alias, current)
    # Dataclass-generated constructors also capture default factories in closure
    # cells. Updating module aliases alone leaves, e.g., ChiralExtrapolation()
    # constructing a PolynomialModel of the previous class generation.
    def factory(value: Any) -> Any:
        if isinstance(value, type) and value.__module__.startswith('betafn._analysis_engine.'):
            current = getattr(sys.modules.get(value.__module__), value.__name__, None)
            if (isinstance(current, type) and current.__module__ == value.__module__
                    and current.__qualname__ == value.__qualname__):
                return current
        return value

    for cls in classes:
        for field in fields(cls):
            field.default_factory = factory(field.default_factory)
        initializer = cls.__dict__.get('__init__')
        for cell in getattr(initializer, '__closure__', None) or ():
            try:
                previous = cell.cell_contents
            except ValueError:  # empty closure cell
                continue
            current = factory(previous)
            if current is not previous:
                cell.cell_contents = current


def enable_notebook_reload() -> None:
    """Repair current toolkit type aliases and install an idempotent pre-cell hook.

    Call after enabling IPython autoreload. This changes no numerical result
    and does not relax model validation. Outside IPython it raises clearly.
    """
    from IPython import get_ipython

    shell = get_ipython()
    if shell is None:
        raise RuntimeError('enable_notebook_reload requires an IPython/Jupyter session')
    _synchronize_types()
    callbacks = shell.events.callbacks['pre_run_cell']
    # The hook module may itself have reloaded; remove previous generations.
    for callback in tuple(callbacks):
        if (getattr(callback, '__module__', None) == __name__
                and getattr(callback, '__name__', None) == '_synchronize_types'):
            shell.events.unregister('pre_run_cell', callback)
    shell.events.register('pre_run_cell', _synchronize_types)
