"""Packaged, theory- and figure-specific publication presentation."""
from __future__ import annotations

import json
from dataclasses import MISSING, fields, is_dataclass, replace
from importlib.resources import files

from ..core.errors import PlottingError
from ..theory.systems import (LoopModel, XYModel, HeightModel, LatticeGaugeTheory,
                              CausalDynamicalTriangulations)
from .style import PlotStyle

_MODELS = {LoopModel: "loop_model", XYModel: "xy_model", HeightModel: "height_model",
           LatticeGaugeTheory: "lattice_gauge_theory",
           CausalDynamicalTriangulations: "causal_dynamical_triangulations"}


def publication_options(theory, plot):
    """Resolve one exact plot class and optional fixed-theory parameter variants."""
    model = _MODELS.get(type(theory))
    if model is None:
        raise PlottingError(f"no publication metadata for theory {type(theory).__name__}")
    resource = files("betafn._analysis_engine.plotting").joinpath(
        model, "publication", f"{type(plot).__name__}.json")
    if not resource.is_file():
        raise PlottingError(f"no publication metadata for {type(theory).__name__} / {type(plot).__name__}")
    try:
        data = json.loads(resource.read_text(encoding="utf-8"))
        if set(data) != {"schema", "defaults", "variants"} or data["schema"] != 1:
            raise ValueError("expected schema 1, defaults and variants")
        fixed = {f.name: getattr(theory, f.name) for f in fields(theory) if f.init}
        selected = []
        for variant in data["variants"]:
            if set(variant) != {"match", "options"} or not variant["match"]:
                raise ValueError("variants require nonempty match and options")
            if not set(variant["match"]) <= fixed.keys():
                raise ValueError("variant uses unknown fixed theory parameters")
            if all(fixed[k] == v for k, v in variant["match"].items()):
                selected.append(variant["options"])
        if len(selected) > 1:
            raise ValueError("multiple variants match this theory")
        if getattr(theory, "phase", None) is not None and not any(
                variant["match"].get("phase") == theory.phase and
                all(fixed[k] == v for k, v in variant["match"].items())
                for variant in data["variants"]):
            raise ValueError("no publication variant for this phase")
        options = dict(data["defaults"])
        if selected:
            variant = selected[0]
            options.update({k: v for k, v in variant.items() if k not in ("style", "plot_settings")})
            options["style"] = {**options.get("style", {}), **variant.get("style", {})}
            options["plot_settings"] = {**options.get("plot_settings", {}), **variant.get("plot_settings", {})}
        if not set(options) <= {"style", "legend", "xlim", "ylim", "xlabel", "ylabel", "title", "plot_settings"}:
            raise ValueError("unknown presentation option")
        if not isinstance(options.get("legend"), bool):
            raise ValueError("legend must be a boolean")
        style = dict(options.get("style", {}))
        if "panel_size" in style:
            style["panel_size"] = tuple(style["panel_size"])
        options["style"] = PlotStyle(**style)
        return options
    except (ValueError, TypeError, KeyError) as error:
        raise PlottingError(f"invalid publication metadata in {resource}: {error}") from error


def publication_plot(plot, options):
    """Apply figure-specific presentation options, rejecting call-site tweaks."""
    values = options.get('plot_settings', {})
    if not isinstance(values, dict) or not is_dataclass(plot):
        if values:
            raise PlottingError('publication plot settings require a dataclass plot')
        return plot
    available = {item.name: item for item in fields(plot) if item.init}
    for name in values:
        if name not in available:
            raise PlottingError(f'unknown publication plot setting {name!r}')
        item = available[name]
        default = item.default if item.default is not MISSING else (
            item.default_factory() if item.default_factory is not MISSING else MISSING)
        if default is MISSING or getattr(plot, name) != default:
            raise PlottingError(f'edit publication metadata rather than overriding {name}')
    normalized = {name: tuple(value) if isinstance(value, list) else value for name, value in values.items()}
    return replace(plot, **normalized)
