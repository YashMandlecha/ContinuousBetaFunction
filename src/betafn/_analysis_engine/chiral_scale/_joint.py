"""Internal profiled joint fit, preserving the original source response.

Public validation and immutable results live in api.py. No repository paths,
process-global configuration, or data loading belong in this numerical kernel.

Sources. Exact profiling of the linear amplitudes (variable projection): Golub and Pereyra,
SIAM J. Numer. Anal. 10 (1973) 413–432, https://doi.org/10.1137/0710036. Lattice spacings as
latent uncertain coordinates and the Bruno–Sommer response: Bruno and Sommer, Comput. Phys.
Commun. 285 (2023) 108643, Appendix A. Model: docs/chiral-scale.md, "Method".
"""
import numpy as np
import gvar as gv
import mpmath as mp
from scipy import linalg, optimize
from ._constants import TREF
from ._numerics import covariance_factor, finite_integral, record, sampling_factor

class Problem:
    """Latent a²/TREF and linear power/cutoff amplitudes, profiled exactly.

    cutoff='free': separate cutoff coefficient at every time.
    cutoff='logK': degree K polynomial in log(t/TREF), with an intercept.
    flexible=True replaces SFTX with an independent continuum value per time.
    """
    def __init__(self, data, tr, low=.012, high=.020, spacings=4, degree=2,
                 cutoff='free', family='D4D6', wilson=0, flexible=False,
                 channel='symanzik/s/0.025', extra_power=None):
        self.data, self.tr = data, tr
        self.ts, self.inputs = data.select(low, high, spacings, channel)
        self.n, self.nt = spacings, len(self.ts)
        self.degree, self.family, self.wilson = degree, family, wilson
        self.flexible, self.cutoff = flexible, cutoff
        self.mu = gv.mean(self.inputs)
        self.physical_cov = gv.evalcov(self.inputs)
        self.sigma = gv.sdev(self.inputs)
        self.W = np.diag(1/self.sigma)
        if cutoff.startswith('free2log'):
            if degree != 3:
                raise ValueError('free2log requires a cubic cutoff expansion')
            self.Zs = [np.eye(self.nt), np.eye(self.nt), np.vander(
                np.log(self.ts/TREF), int(cutoff[8:])+1, increasing=True)]
        else:
            Z = np.eye(self.nt) if cutoff == 'free' else np.vander(
                np.log(self.ts/TREF), int(cutoff[3:])+1, increasing=True)
            self.Zs = [Z]*degree
        self.nc = sum(Z.shape[1] for Z in self.Zs)
        self.np = self.nt if flexible else tr.parts(np.log(.04), self.ts, family, wilson)[2].shape[1]
        self.extra_power = np.empty((self.nt, 0)) if extra_power is None else np.array(extra_power, dtype=float, copy=True)
        if self.extra_power.ndim != 2 or self.extra_power.shape[0] != self.nt or not np.isfinite(self.extra_power).all():
            raise ValueError('additional power shapes must have one finite row per selected time')
        if flexible and self.extra_power.shape[1]:
            raise ValueError('additional power shapes are not defined for independent continuum values')
        self.np += self.extra_power.shape[1]
        self.offset = 0 if flexible else 1
        self.k = self.offset+self.np+self.nc
        if len(self.mu) <= self.k+self.n:
            raise ValueError('no residual degrees of freedom')
        self.bounds = tr.bounds(self.ts) if not flexible else None

    def base_design(self, logt, z, **kw):
        if self.flexible:
            base = np.zeros(self.nt); power = np.eye(self.nt)
        else:
            chi, mass, power = self.tr.parts(logt, self.ts, self.family, self.wilson, **kw)
            base = chi+mass['delta']
        power = np.column_stack((power, self.extra_power))
        x = z[:, None]*TREF/self.ts
        columns = [np.tile(power, (self.n, 1))]
        for d, Z in enumerate(self.Zs, 1):
            columns.append((x[:, :, None]**d*Z[None, :, :]).reshape(self.n*self.nt, -1))
        A = np.vstack((np.zeros((self.n, self.np+self.nc)), np.column_stack(columns)))
        b = np.r_[z, np.tile(base, self.n)]
        return b, A

    def predict(self, p, **kw):
        b, A = self.base_design(None if self.flexible else p[0], p[self.k:], **kw)
        return b+A@p[self.offset:self.k]

    def cutoff_terms(self, p):
        start = self.offset+self.np
        terms = []
        for Z in self.Zs:
            terms.append(Z@p[start:start+Z.shape[1]])
            start += Z.shape[1]
        return terms

    def log_step(self, logt, requested=2e-5):
        # bounds() already leaves a 1e-5 buffer inside the physical domains.
        # Keep central derivatives inside that buffer while searching a bound.
        return min(requested,max(1e-8,.4*(logt-self.bounds[0]+1e-5)))

    def jac(self, p):
        z = p[self.k:]
        _, A = self.base_design(None if self.flexible else p[0], z)
        J = np.zeros((len(self.mu), len(p)))
        J[:, self.offset:self.k] = A
        J[:self.n, self.k:] = np.eye(self.n)
        if not self.flexible:
            h = self.log_step(p[0])
            pp = p.copy(); pm = p.copy(); pp[0] += h; pm[0] -= h
            J[:, 0] = (self.predict(pp)-self.predict(pm))/(2*h)
        x = z[:, None]*TREF/self.ts
        deriv = np.zeros_like(x)
        for d, term in enumerate(self.cutoff_terms(p), 1):
            deriv += d*x**(d-1)*term[None, :]*TREF/self.ts
        for e in range(self.n):
            J[self.n+e*self.nt:self.n+(e+1)*self.nt, self.k+e] = deriv[e]
        return J

    def profile(self, x, observed):
        logt, z = (None, x) if self.flexible else (x[0], x[1:])
        b, A = self.base_design(logt, z)
        WA = self.W@A
        scales = np.linalg.norm(WA, axis=0)
        c, _, rank, _ = linalg.lstsq(WA/scales, self.W@(observed-b), lapack_driver='gelsy')
        if rank != A.shape[1]:
            raise ValueError('linear design is numerically rank deficient; no mode removed')
        c /= scales
        p = np.r_[c, z] if self.flexible else np.r_[logt, c, z]
        return self.W@(b+A@c-observed), p

    def profile_jac(self, x, observed):
        """Exact variable-projection derivative, including residual curvature.

        Finite differencing a profiled residual at sqrt(eps) resolves arithmetic
        cancellation in highly correlated fits. Differentiate the normal
        equations instead; no covariance or model mode is dropped.
        """
        residual, p = self.profile(x, observed)
        logt, z = (None, x) if self.flexible else (x[0], x[1:])
        _, A = self.base_design(logt, z)
        WA = self.W@A; scales = np.linalg.norm(WA, axis=0)
        q, r = linalg.qr(WA/scales, mode='economic')
        nonlinear = ([] if self.flexible else [0])+list(range(self.k, len(p)))
        V = self.W@self.jac(p)[:, nonlinear]
        result = V-q@(q.T@V)
        derivatives = []
        if not self.flexible:
            h = self.log_step(logt)
            derivatives.append((self.base_design(logt+h,z)[1]-self.base_design(logt-h,z)[1])/(2*h))
        xt = z[:,None]*TREF/self.ts
        for e in range(self.n):
            dA = np.zeros_like(A); start = self.np
            for degree, Z in enumerate(self.Zs, 1):
                dA[self.n+e*self.nt:self.n+(e+1)*self.nt,start:start+Z.shape[1]] = (
                    degree*xt[e]**(degree-1)*TREF/self.ts)[:,None]*Z
                start += Z.shape[1]
            derivatives.append(dA)
        for j, dA in enumerate(derivatives):
            rhs = (self.W@dA).T@residual/scales
            result[:,j] -= q@linalg.solve_triangular(r.T,rhs,lower=True)
        return result

    def fit(self, observed=None, start=None, multistart=True):
        observed = self.mu if observed is None else np.asarray(observed)
        z = observed[:self.n]
        if self.flexible:
            starts = [z]; lower = np.zeros(self.n); upper = np.full(self.n, np.inf)
            scale = self.sigma[:self.n]
        else:
            lo, hi = self.bounds
            lower = np.r_[lo, np.zeros(self.n)]; upper = np.r_[hi, np.full(self.n, np.inf)]
            scale = np.r_[.15, self.sigma[:self.n]]
            if start is not None and not multistart:
                starts = [np.r_[np.clip(start[0], lo+1e-7, hi-1e-7), z]]
            else:
                grid = np.linspace(lo+3e-5, hi-3e-5, 41)
                loss = np.array([np.sum(self.profile(np.r_[v, z], observed)[0]**2) for v in grid])
                ix = [j for j in range(1, len(grid)-1) if loss[j] <= loss[j-1] and loss[j] <= loss[j+1]]
                ix += [int(np.argmin(loss))]
                starts = [np.r_[grid[j], z] for j in sorted(set(ix))]
                if start is not None:
                    starts.append(np.r_[np.clip(start[0], lo+1e-7, hi-1e-7), start[self.k:]])
        solutions = []
        for initial in starts:
            sol = optimize.least_squares(lambda x:self.profile(x, observed)[0], initial,
                jac=lambda x:self.profile_jac(x, observed), bounds=(lower, upper), x_scale=scale,
                ftol=2e-11, xtol=2e-11, gtol=1e-8, max_nfev=1000)
            residual, p = self.profile(sol.x, observed)
            solutions.append((float(residual@residual), sol, p))
        loss, sol, p = min(solutions, key=lambda item:item[0])
        retried = not sol.success
        if retried:
            sol = optimize.least_squares(lambda x:self.profile(x, observed)[0], sol.x,
                jac=lambda x:self.profile_jac(x, observed), bounds=(lower, upper), x_scale=scale,
                ftol=2e-11, xtol=2e-11, gtol=1e-8, max_nfev=12000)
            residual, p = self.profile(sol.x, observed)
            loss = float(residual@residual)
        return dict(p=p, loss=loss, prediction=self.predict(p), success=bool(sol.success),
            message=sol.message, evaluations=sol.nfev, starts=len(starts),
            retried=retried,
            at_boundary=False if self.flexible else bool(min(p[0]-self.bounds[0], self.bounds[1]-p[0]) < 1e-5))

    def source(self, p):
        """Same beta object at every flow point AND finite matching anchor."""
        if self.flexible:
            return self.inputs-gv.mean(self.inputs)
        beta, tr = self.data.beta, self.tr
        chi = tr.parts(p[0], self.ts, self.family, self.wilson)[0]
        Ig = np.array([finite_integral(beta.evaluate, float(u), order=96) for u in chi])
        Is = finite_integral(beta.evaluate, tr.anchor, order=96)
        shift = np.r_[np.zeros(self.n), np.tile(-tr.curve(chi)*(Ig-gv.mean(Ig)), self.n)]
        h = 1e-4
        deriv = (self.predict(p, istar=tr.Istar+h)-self.predict(p, istar=tr.Istar-h))/(2*h)
        shift += deriv*(Is-gv.mean(Is))
        for j, name in enumerate(('mc', 'ratio')):
            center = float(gv.mean(self.data.masses[j])); h = center*1e-4
            deriv = (self.predict(p, **{name:center+h})-self.predict(p, **{name:center-h}))/(2*h)
            shift += deriv*(self.data.masses[j]-center)
        return self.inputs-gv.mean(self.inputs)-shift

    def quantify(self, fit, trials=8192):
        p = fit['p']; J = self.jac(p); WJ = self.W@J
        source = self.source(p); C = gv.evalcov(source); root, sampling = sampling_factor(C)
        # Include observed-residual curvature in the estimator response. Only
        # the log time and latent spacings make the prediction nonlinear.
        wr = self.W.T@self.W@(self.predict(p)-self.mu)
        H = WJ.T@WJ
        curvature = np.zeros_like(H)
        nonlinear = ([] if self.flexible else [0])+list(range(self.k, len(p)))
        for j in nonlinear:
            h = 2e-5*max(abs(p[j]), .1)
            if not self.flexible and j == 0:
                h = self.log_step(p[0],h)
            pp = p.copy(); pm = p.copy(); pp[j] += h; pm[j] -= h
            curvature[:, j] = ((self.jac(pp)-self.jac(pm))/(2*h)).T@wr
        linear = list(range(self.offset, self.k))
        curvature[np.ix_(nonlinear, linear)] = curvature[np.ix_(linear, nonlinear)].T
        H += (curvature+curvature.T)/2
        scale = np.sqrt(np.diag(WJ.T@WJ)); scaledH = H/scale[:, None]/scale[None, :]
        hcondition = float(np.linalg.cond(scaledH))
        if hcondition > 1e10:
            # Form the normal product at high precision, rather than merely
            # solving a normal matrix whose small directions were rounded away.
            context = mp.mp.clone()
            context.dps = 60
            mJ = context.matrix(WJ.tolist()); mW = context.matrix(self.W.tolist())
            mH = mJ.T*mJ+context.matrix(((curvature+curvature.T)/2).tolist())
            response = np.array((mH**-1*mJ.T*mW).tolist(), float)
        else:
            response = linalg.solve(scaledH, (WJ.T@self.W)/scale[:, None], assume_a='sym')/scale[:, None]
        pg = p+response@source
        q, r = linalg.qr(WJ/scale, mode='economic')
        projected = (np.eye(len(self.mu))-q@q.T)@self.W@root
        draws = np.random.default_rng(47021).normal(size=(trials, len(self.mu)))@projected.T
        Q = float(np.mean(np.sum(draws*draws, axis=1) >= fit['loss']))
        out = {k:v for k, v in fit.items() if k not in ('p', 'prediction')}
        out.update(parameters=record(pg), prediction=fit['prediction'].tolist(),
            residual=(fit['prediction']-self.mu).tolist(), Q=Q, Q_trials=trials,
            Q_MC_error=float(np.sqrt(Q*(1-Q)/trials)), Q_zero_upper95=3/trials if Q == 0 else None,
            Q_sampling_root=sampling,
            expected_loss=float(np.sum(projected**2)), residual_dof=len(self.mu)-len(p),
            scaled_hessian_min=float(np.linalg.eigvalsh(scaledH)[0]),
            scaled_hessian_condition=hcondition,
            response_arithmetic='60 digits' if hcondition > 1e10 else 'float64',
            response_caution='strong local degeneracy; require nonlinear refits' if hcondition > 1e10 else None,
            scaled_jacobian_condition=float(np.linalg.cond(r)),
            scaled_score_norm=float(np.linalg.norm(WJ.T@(self.W@(self.predict(p)-self.mu))/scale)),
            physical_correlation_condition=float(np.linalg.cond(gv.evalcorr(self.inputs))),
            source_covariance=C.tolist(), response=response.tolist(),
            minimum_t_over_a2=float(min(self.ts)/max(self.mu[:self.n]*TREF)),
            maximum_spacing_pull=float(max(abs(p[self.k:]-self.mu[:self.n])/self.sigma[:self.n])),
            times_fm2=self.ts.tolist())
        if self.flexible:
            out['continuum'] = record(pg[:self.nt])
        else:
            out['t0_fm2'] = record([gv.exp(pg[0])])
            chi, mass, power = self.tr.parts(p[0], self.ts, self.family, self.wilson)
            power = np.column_stack((power, self.extra_power))
            out.update(chi_u=chi.tolist(), mass_delta_u=mass['delta'].tolist(),
                power_delta_u=(power@p[1:1+self.np]).tolist(),
                continuum=(chi+mass['delta']+power@p[1:1+self.np]).tolist(),
                alpha=mass['alpha'].tolist(), charm_m2t=mass['z_charm'].tolist(),
                mass_nlo=mass.get('mass_nlo', mass['delta']).tolist(),
                mass_nnlo=mass.get('mass_nnlo', np.zeros(self.nt)).tolist(),
                physical_only_t0_sdev=float(gv.sdev(np.exp(p[0])*(response[0]@(self.inputs-self.mu)))))
        return out


def freeze_full_metric(problem, source_covariance):
    problem.W, error = covariance_factor(source_covariance, inverse=True)
    return error


def run_case(data, tr, config, full=False):
    problem = Problem(data, tr, **config)
    fit = problem.fit(); result = problem.quantify(fit)
    if full:
        error = freeze_full_metric(problem, result['source_covariance'])
        fit = problem.fit(start=fit['p']); result = problem.quantify(fit)
        result['whitening_error'] = error
    return problem, fit, result
