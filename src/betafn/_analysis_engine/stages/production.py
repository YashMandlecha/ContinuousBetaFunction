"""Resolve shipped, theory-specific production stage configurations.

Profiles are declarative data; no Python expressions or arbitrary imports are
executed. All scientific fields are specified by a profile, and a hash of the
profile file accompanies the resolved configuration.
"""
from __future__ import annotations

from dataclasses import MISSING, fields, replace
import hashlib
from importlib.resources import files
import json
from pathlib import Path

from ..core.errors import ConfigurationError
from ..theory.systems import (LoopModel, XYModel, HeightModel, LatticeGaugeTheory,
                              CausalDynamicalTriangulations)

_MODELS = {LoopModel: 'loop_model', XYModel: 'xy_model', HeightModel: 'height_model',
           LatticeGaugeTheory: 'lattice_gauge_theory',
           CausalDynamicalTriangulations: 'causal_dynamical_triangulations'}
_RUNTIME = {'workers', 'verbosity', 'checkpoint_path', 'load_checkpoint', 'save_checkpoint',
            'production', '_production_origin'}
_CONSTRUCTORS = {'CorrectionConfiguration', 'StatisticsConfiguration', 'RawCoupling',
                 'TieredBartlettLongRunCovariance', 'BartlettLongRunCovariance',
                 'PolynomialModel', 'PowerTermsModel', 'FlowDerivative', 'JointVolumeFit',
                 'SharedCoefficients', 'KosterlitzThoulessLength', 'UncorrelatedFit', 'FullCovariance',
                 'JointModel', 'JointRegion', 'AnchoredPolynomialModel', 'CutoffPolynomial',
                 'InterpolationFitOptions', 'InterpolationRegion', 'JointInterpolationContinuum',
                 'EndpointAnchor', 'DegreeSelection',
                 'JointRange', 'WindowCriteria', 'StabilityBudget', 'WindowResampling',
                 'ReplicaBartlett', 'Replica', 'ReplicaLayout', 'FiniteVolumeNormalization',
                 'FiniteLatticeTreeLevelNormalization', 'ShiftedErrors', 'AdditivePerturbativeModel'}
_REFERENCES = {'phase', 'n', 'field', 'lattice', 'flow', 'action', 'potential', 'nc', 'nf',
               'gauge_action', 'fermion_action', 'delta', 'topology',
               'finite_volume_powers', 'ordered_above_critical', 'critical_weight',
               'dense_weight', 'length_law', 'infrared_zero', 'ultraviolet_zero'}
_CALLS = {'continuum_anchor', 'cutoff_model', 'thermal_dimension'}


def validate_production_selector(value):
    if type(value) is bool:
        return
    if isinstance(value, str) and value and all(c.isalnum() or c in '_-' for c in value):
        return
    raise ConfigurationError('production must be False, True, or a nonempty profile name')


def _reference(theory, name):
    if name not in _REFERENCES:
        raise ConfigurationError(f'unsupported production theory reference {name!r}')
    if hasattr(theory, name):
        return getattr(theory, name)
    return getattr(theory.reference, name)


def _decode(value, theory, source=None):
    if isinstance(value, list):
        return tuple(_decode(item, theory, source) for item in value)
    if not isinstance(value, dict):
        return value
    if '$ref' in value and len(value) == 1:
        return _reference(theory, value['$ref'])
    if '$source' in value and len(value) == 1:
        import gvar as gv
        import numpy as np
        spec = value['$source']
        if source is None or not hasattr(source, 'trajectories'):
            raise ConfigurationError('production source expression needs an infinite-volume result')
        if any(len(trajectory.channels) != 1 for trajectory in source.trajectories):
            raise ConfigurationError('production source expression requires one channel per trajectory')
        operation = spec.get('op')
        if operation == 'minimum_coupling' and set(spec) == {'op', 'min_time', 'offset'}:
            candidates = [float(gv.mean(g)) for trajectory in source.trajectories
                          for channel in trajectory.channels
                          for time, g in zip(channel.flow_times, channel.coupling) if time >= spec['min_time']]
            if not candidates or not np.isfinite(candidates).all():
                raise ConfigurationError('production source expression has no finite couplings in its time range')
            return min(candidates) + float(spec['offset'])
        if operation == 'dense_endpoint' and set(spec) == {'op', 'bare_boundary', 'reference', 'offset'}:
            boundary = float(_decode(spec['bare_boundary'], theory, source))
            candidates = [float(gv.mean(g)) for trajectory in source.trajectories
                          if float(trajectory.key.coupling.replace('p', '.')) >= boundary
                          for g in trajectory.channels[0].coupling]
            if not candidates or not np.isfinite(candidates).all():
                raise ConfigurationError('dense endpoint needs finite data in the dense region')
            return min(min(candidates), float(_decode(spec['reference'], theory, source))) + float(spec['offset'])
        if operation == 'first_branch_upper' and set(spec) == {
                'op', 'critical', 'critical_factor', 'end', 'max_time', 'upper_factor'}:
            threshold = float(_decode(spec['critical'], theory, source)) * float(spec['critical_factor'])
            end = float(_decode(spec['end'], theory, source))
            chosen = []
            for trajectory in source.trajectories:
                bare = float(trajectory.key.coupling.replace('p', '.'))
                if bare <= threshold:
                    continue
                channel = trajectory.channels[0]
                early = [float(gv.mean(g)) for time, g in zip(channel.flow_times, channel.coupling)
                         if time <= spec['max_time']]
                if early and np.isfinite(early).all() and max(early) < end:
                    chosen.append(bare)
                else:
                    break
            if not chosen:
                raise ConfigurationError('no first-branch trajectory meets the declared selection')
            return max(chosen) * float(spec['upper_factor'])
        raise ConfigurationError('unsupported production source expression')
    if '$mul' in value and len(value) == 1:
        result = 1
        for item in value['$mul']:
            result *= _decode(item, theory, source)
        return result
    if '$sum' in value and len(value) == 1:
        return sum(_decode(item, theory, source) for item in value['$sum'])
    if '$enum' in value and len(value) == 1:
        from .statistics import UnresolvedAutocorrelationAction
        if value['$enum'] != 'UnresolvedAutocorrelationAction.Record':
            raise ConfigurationError('unsupported production enum')
        return UnresolvedAutocorrelationAction.Record
    if '$call' in value and set(value) <= {'$call', 'args', 'kwargs'}:
        method = value['$call']
        if method not in _CALLS:
            raise ConfigurationError(f'unsupported production reference method {method!r}')
        return getattr(theory.reference, method)(*[_decode(v, theory, source) for v in value.get('args', [])],
                                                  **{k: _decode(v, theory, source) for k, v in value.get('kwargs', {}).items()})
    if '$type' in value and set(value) <= {'$type', 'args', 'kwargs'}:
        name = value['$type']
        if name not in _CONSTRUCTORS:
            raise ConfigurationError(f'unsupported production constructor {name!r}')
        if name == 'DegreeSelection':
            from .joint import DegreeSelection
            constructor = DegreeSelection
        else:
            import betafn._analysis_engine as gf
            constructor = getattr(gf, name)
        return constructor(*[_decode(v, theory, source) for v in value.get('args', [])],
                           **{k: _decode(v, theory, source) for k, v in value.get('kwargs', {}).items()})
    if any(str(key).startswith('$') for key in value):
        raise ConfigurationError('invalid production expression')
    return {key: _decode(item, theory, source) for key, item in value.items()}


def _matches(theory, conditions):
    for key, condition in conditions.items():
        actual = _reference(theory, key)
        if isinstance(condition, dict):
            for op, target in condition.items():
                if op == 'lt' and not actual < target or op == 'lte' and not actual <= target or op == 'gt' and not actual > target or op == 'ne' and actual == target:
                    return False
                if op not in ('lt', 'lte', 'gt', 'ne'):
                    raise ConfigurationError(f'unsupported production condition {op!r}')
        elif actual != condition:
            return False
    return True


def resolve_production(theory, configuration, *, source=None):
    """Return a fully explicit configuration from one selected metadata profile."""
    selector = getattr(configuration, 'production', False)
    if selector is False:
        return configuration
    if selector is True:
        profile = 'main'
    elif isinstance(selector, str) and selector and all(c.isalnum() or c in '_-' for c in selector):
        profile = selector
    else:
        raise ConfigurationError('production must be False, True, or a profile name')
    model = _MODELS.get(type(theory))
    if model is None:
        raise ConfigurationError(f'no production profiles for {type(theory).__name__}')
    resource = files('betafn._analysis_engine.stages').joinpath(model, 'production', type(configuration).__name__ + '.json')
    if not resource.is_file():
        raise ConfigurationError(f'no production profile for {type(theory).__name__} / {type(configuration).__name__}')
    from ..setup import DatasetConfiguration, ProcessingConfiguration
    is_processing = isinstance(configuration, ProcessingConfiguration)
    if is_processing:
        if not isinstance(configuration.dataset, (str, Path)):
            raise ConfigurationError('production processing requires dataset as a directory path')
        if configuration.correction is not None or configuration.averaging is not None:
            raise ConfigurationError('edit production metadata rather than overriding correction or averaging')
    else:
        for item in fields(configuration):
            if not item.init or item.name in _RUNTIME:
                continue
            if item.default is not MISSING:
                default = item.default
            elif item.default_factory is not MISSING:
                default = item.default_factory()
            else:
                raise ConfigurationError(f'production configuration requires a default for {item.name}')
            if getattr(configuration, item.name) != default:
                raise ConfigurationError(f'edit production metadata rather than overriding {item.name}')
    try:
        payload = resource.read_bytes()
        document = json.loads(payload)
        if set(document) != {'schema', 'profiles'} or document['schema'] != 1:
            raise ValueError('expected schema 1 and profiles')
        variants = document['profiles'][profile]
        if any('phase' not in variant.get('when', {}) for variant in variants):
            raise ValueError('each variant must explicitly identify its phase')
        matched = [variant for variant in variants if _matches(theory, variant['when'])]
        if len(matched) != 1:
            raise ValueError(f'expected one matching {profile!r} variant, found {len(matched)}')
        settings = matched[0]['settings']
        required = {f.name for f in fields(configuration) if f.init and f.name not in _RUNTIME}
        if set(settings) != required:
            raise ValueError(f'profile fields must be exactly {sorted(required)}')
        decoded = {key: _decode(value, theory, source) for key, value in settings.items()}
        if is_processing:
            decoded['dataset'] = DatasetConfiguration(path=configuration.dataset, **decoded['dataset'])
        origin = f'{model}/production/{type(configuration).__name__}.json#{profile}@{hashlib.sha256(payload).hexdigest()}'
        return replace(configuration, **decoded, production=False, _production_origin=origin)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ConfigurationError(f'invalid or unavailable production profile {profile!r} in {resource}: {error}') from error


def resolve_from_source(configuration, source):
    """Resolve a production stage from a source carrying its processing theory."""
    from .process import ProcessingResult
    current = source
    while current is not None and not isinstance(current, ProcessingResult):
        current = getattr(current, 'source', None)
    theory = getattr(current, 'theory', None)
    if theory is None:
        raise ConfigurationError('production stage requires a source with a recorded theory; use RunningCoupling')
    return resolve_production(theory, configuration, source=source)
