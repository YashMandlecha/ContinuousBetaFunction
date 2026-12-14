# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/wilson_tree_exact.py (sha256 43ffb05e01d1d99c), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Exact s-tree heat kernel in a form stable for all finite positive t.

B's equivalent Kummer form of exp(-z) I0(z), following the verified
Wilson-log implementation. The logarithmic derivative uses a ratio of
1F1 functions and avoids subtracting I1/I0 from1 at huge t. No physical
large-t expansion is substituted. Output scaling precedes conversion.
"""
from functools import lru_cache
import mpmath as mp
import numpy as np


@lru_cache(maxsize=1024)
def scaled_tree_s(t,digits=65):
    if not np.isfinite(t) or t<0:raise ValueError('Require finite t>=0')
    with mp.workdps(digits):
        t=mp.mpf(float(t));A=2*t
        phi=mp.hyp1f1(mp.mpf(1)/2,1,-4*A)
        first=mp.hyp1f1(mp.mpf(3)/2,2,-4*A)
        den=3*t*t*phi**4;beta=16*t*first/phi
        return tuple(np.longdouble(mp.nstr(v,digits)) for v in (den,beta))
