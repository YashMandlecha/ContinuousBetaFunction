"""Conditional all-four-massless t0 from physical gradient-flow data.

See ``docs/chiral-scale.md`` for assumptions, finite domains, and uncertainty
semantics. Importing this submodule does not load data or run calculations.
"""
from .api import (
    ChiralScaleCalculation, ChiralScaleError, ChiralScalePlan, ChiralScaleResult,
    EnergyCoefficients, FitDiagnostics, FitMetric, FlowConvention,
    MassInputs, MasslessBeta, PhysicalFlowData,
)
from .averaging import (
    CandidateExclusion, CandidateFailure, ChiralScaleAverageResult, ChiralScaleModelAverage,
    ModelAverageError,
)
from .profiling import ChiralScaleProfiler, ChiralScaleProfileResult, FlowDeformation, ProfilePoint
from .continuum import (CommonContinuumData, CommonContinuumPlan, CommonContinuumCalculation,
                        CommonContinuumResult, FlowHoldout)
from .analysis import PhysicalFlowProjection, ChiralScaleAnalysis, ChiralScaleAnalysisResult, ScaleVariationGroup

__all__ = [
    'ChiralScaleCalculation', 'ChiralScaleError', 'ChiralScalePlan',
    'ChiralScaleResult', 'EnergyCoefficients', 'FitDiagnostics', 'FitMetric',
    'FlowConvention', 'MassInputs', 'MasslessBeta', 'PhysicalFlowData',
    'CandidateExclusion', 'CandidateFailure', 'ChiralScaleAverageResult', 'ChiralScaleModelAverage',
    'ModelAverageError',
    'ChiralScaleProfiler', 'ChiralScaleProfileResult', 'FlowDeformation', 'ProfilePoint',
    'CommonContinuumData', 'CommonContinuumPlan', 'CommonContinuumCalculation',
    'CommonContinuumResult', 'FlowHoldout',
    'PhysicalFlowProjection', 'ChiralScaleAnalysis', 'ChiralScaleAnalysisResult', 'ScaleVariationGroup',
]
