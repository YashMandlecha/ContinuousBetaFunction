"""Compatibility exports for batched GVar moments.

The optimized local implementation is also usable during native preparation,
without importing the optional fit/physical-scale engine. Adapted from
GradientFlowRGToolkit 5d07b1d (MIT); see numeric_uncertainty.py.
"""
from ...numeric_uncertainty import standard_deviations,paired_moments,_variances
