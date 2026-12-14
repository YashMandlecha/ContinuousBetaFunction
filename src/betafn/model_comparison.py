"""Three order-4 interpolation analyses shared by both nf4 notebooks."""

from __future__ import annotations

import csv
import copy
from dataclasses import dataclass
from pathlib import Path

import gvar as gv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np


@dataclass(frozen=True)
class ModelCase:
	name: str
	description: str
	spec: object


def build_model_cases(bf, interpolation_spec, width=10.0):
	"""Return the three selected order-4 interpolation forms.

	``beta_fit2_order4`` exactly follows the sample notebook:
	    beta(x) = p0 + x^2 (p1 + p2*x + p3*x^2).
	``origin_constrained_order4`` removes the nonphysical constant:
	    beta(x) = x^2 (p0 + p1*x + p2*x^2).
	``multiplicative_pt3_order4`` is the existing PT-constrained form:
	    beta_PT3(x) * (1 + c1*u + ... + c4*u^4), u=x/(4*pi).
	``multiplicative_pt3_free_c0_order4`` tests the same correction with a
	data-determined leading factor c0 instead of fixing it to one.
	All three use x errors in the interpolation fit.
	"""

	def beta_fit2(x, p):
		x = np.asarray(x)
		return p["p"][0] + x * x * gv.powerseries.PowerSeries(p["p"][1:])(x)

	def origin_constrained(x, p):
		x = np.asarray(x)
		return x * x * gv.powerseries.PowerSeries(p["p"])(x)

	def multiplicative_pt3_free_c0(x, p):
		x = np.asarray(x)
		u = x / bf.perturbative_beta_function.nrm
		correction = p["pt_c0"][0]
		term = 1.0
		for order in range(1, 5):
			term = term * u
			correction = correction + p[f"pt_c{order}"][0] * term
		return bf.perturbative_beta_function(x, loops=3) * correction

	return [
		ModelCase(
			name="beta_fit2_order4",
			description="Sample-notebook form: free constant and free x^2, x^3, x^4 coefficients; no x term.",
			spec=interpolation_spec(
				fcn=beta_fit2,
				prior=None,
				p0={"p": [0.0, 0.0, 0.0, 0.0]},
				xerrors=True,
			),
		),
		ModelCase(
			name="origin_constrained_order4",
			description="Asymptotic-origin form: beta(0)=0, no x term, and free x^2, x^3, x^4 coefficients.",
			spec=interpolation_spec(
				fcn=origin_constrained,
				prior=None,
				p0={"p": [0.0, 0.0, 0.0]},
				xerrors=True,
			),
		),
		ModelCase(
			name="multiplicative_pt3_order4",
			description="Existing model: exact beta_PT3 multiplied by 1+c1*u+c2*u^2+c3*u^3+c4*u^4.",
			spec=bf.perturbative_interpolation(
				loops=3,
				correction_order=4,
				width=width,
				xerrors=True,
			),
		),
		ModelCase(
			name="multiplicative_pt3_free_c0_order4",
			description="Three-loop PT times c0+c1*u+...+c4*u^4, with c0 inferred from the data.",
			spec=interpolation_spec(
				fcn=multiplicative_pt3_free_c0,
				prior={
					"pt_c0": [gv.gvar(1.0, width)],
					**{f"pt_c{order}": [gv.gvar(0.0, width)] for order in range(1, 5)},
				},
				p0={"pt_c0": 1.0, **{f"pt_c{order}": 0.0 for order in range(1, 5)}},
				xerrors=True,
			),
		),
	]


def _quality_metrics(rows):
	reduced = [row["chi2"] / row["dof"] for row in rows if row.get("dof") not in (None, 0)]
	pvalues = [row["p-value"] for row in rows if row.get("p-value") is not None]
	return {
		"n_fits": len(rows),
		"mean_chi2_per_dof": float(np.mean(reduced)) if reduced else np.nan,
		"median_chi2_per_dof": float(np.median(reduced)) if reduced else np.nan,
		"mean_pvalue": float(np.mean(pvalues)) if pvalues else np.nan,
		"fraction_p_below_0p05": float(np.mean(np.asarray(pvalues) < 0.05)) if pvalues else np.nan,
	}


def _save_figure(fig, base_path):
	"""Save the sample-notebook PDF plus a high-resolution PNG preview."""
	fig.savefig(base_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
	fig.savefig(base_path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
	plt.close(fig)


def _style():
	plt.rcParams.update({
		"text.usetex": True,
		"font.family": "serif",
		"font.size": 15,
		"axes.labelsize": 20,
		"legend.fontsize": 11,
		"xtick.labelsize": 17,
		"ytick.labelsize": 17,
		"axes.linewidth": 1.2,
		"figure.dpi": 150,
		"savefig.dpi": 300,
	})


def _watermark(ax, bf, case, window, stage, continuum_treatment="kernel-correlated continuum"):
	"""Add the analysis choices directly to a plot without covering the data."""
	choice = {
		"beta_fit2_order4": r"free $c_0,c_2,c_3,c_4$",
		"origin_constrained_order4": r"$\beta(0)=0$; free $c_2,c_3,c_4$",
		"multiplicative_pt3_order4": r"3-loop PT $\times(1+\sum_{n=1}^{4}c_nu^n)$",
		"multiplicative_pt3_free_c0_order4": r"3-loop PT $\times(c_0+\sum_{n=1}^{4}c_nu^n)$",
	}[case.name]
	correction = getattr(getattr(bf, "_process_config", None), "correction", "finite-volume")
	correction_text = "TLN corrected" if correction in ("tln", "tree-level-normalization") else "no TLN; finite-volume corrected"
	ax.text(0.5, 0.5, r"\textbf{Preliminary}", transform=ax.transAxes, fontsize=42,
		color="gray", alpha=0.32, ha="center", va="center", rotation=30, zorder=0)
	ax.text(0.58, 0.16,
		rf"\textbf{{{stage}}}\\{choice}; order 4\\{continuum_treatment}\\"
		rf"$t/a^2\in[{window[0]:g},{window[1]:g}]$; {correction_text}\\"
		rf"$p,c,s$ shown; internal $r$: $s=\frac{{5}}{{3}}p-\frac{{2}}{{3}}r$",
		transform=ax.transAxes, fontsize=10.5, color="gray", alpha=0.92,
		ha="center", va="center", fontweight="bold")


def _tag(value):
	return f"{float(value):g}".replace(".", "p")


def _filename(case, window, plot_type, flow, observable="all", suffix=""):
	tmin, tmax = map(_tag, window)
	extra = f"_{suffix}" if suffix else ""
	return f"{plot_type}_{flow}_{observable}_t_{tmin}_{tmax}_{case.name}{extra}"


def _plot_interpolation_quality(bf, case, output_root, flow, observables, window):
	_style()
	colors = {"p": "tab:red", "c": "tab:green", "r": "tab:blue", "s": "tab:gray"}
	labels = {"p": "Wilson", "c": "clover", "r": "rectangle", "s": "Symanzik"}
	fig, (ax_chi, ax_p) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
	for obs in observables:
		quality = bf.ntrp_qof.get(flow, {}).get(obs, {})
		points = []
		for flow_time, metrics in quality.items():
			t = float(flow_time)
			if window[0] <= t <= window[1]:
				dof = metrics.get("dof", 0)
				points.append((t, metrics.get("chi2", np.nan) / dof if dof else np.nan, metrics.get("p-value", np.nan)))
		if not points:
			continue
		points.sort()
		times, reduced, pvalues = map(np.asarray, zip(*points))
		ax_chi.plot(times, reduced, "o-", color=colors.get(obs), label=labels.get(obs, obs))
		ax_p.plot(times, pvalues, "o-", color=colors.get(obs), label=labels.get(obs, obs))
	ax_chi.axhline(1.0, color="gray", linestyle="--", alpha=0.7)
	ax_p.axhline(0.05, color="gray", linestyle="--", alpha=0.7)
	ax_chi.set_ylabel(r"$\chi^2/{\rm dof}$")
	ax_p.set_ylabel(r"$p$-value")
	ax_p.set_xlabel(r"$t/a^2$")
	for ax in (ax_chi, ax_p):
		ax.grid(alpha=0.3); ax.legend(frameon=False)
	_watermark(ax_chi, bf, case, window, "interpolation diagnostics")
	fig.tight_layout()
	_save_figure(fig, output_root / _filename(case, window, "interpolation_qof_vs_flowtime", flow))


def _plot_continuum_quality(bf, case, output_root, flow, observables, window):
	_style()
	colors = {"p": "tab:red", "c": "tab:green", "r": "tab:blue", "s": "tab:gray"}
	labels = {"p": "Wilson", "c": "clover", "r": "rectangle", "s": "Symanzik"}
	fig, (ax_chi, ax_p) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
	for obs in observables:
		g2 = np.asarray(bf.g2s.get(flow, {}).get(obs, []), dtype=float)
		quality = bf.continuum.quality.get(flow, {}).get(obs, [])
		if not len(g2) or not quality:
			continue
		reduced = [q.get("chi2", np.nan) / q.get("dof", np.nan) if q.get("dof", 0) else np.nan for q in quality]
		pvalues = [q.get("p-value", np.nan) for q in quality]
		ax_chi.plot(g2, reduced, "o-", color=colors.get(obs), label=labels.get(obs, obs))
		ax_p.plot(g2, pvalues, "o-", color=colors.get(obs), label=labels.get(obs, obs))
	ax_chi.axhline(1.0, color="gray", linestyle="--", alpha=0.7)
	ax_p.axhline(0.05, color="gray", linestyle="--", alpha=0.7)
	ax_chi.set_ylabel(r"$\chi^2/{\rm dof}$")
	ax_p.set_ylabel(r"$p$-value")
	ax_p.set_xlabel(r"$g^2_{\rm GF}$")
	for ax in (ax_chi, ax_p):
		ax.grid(alpha=0.3); ax.legend(frameon=False)
	_watermark(ax_chi, bf, case, window, "continuum diagnostics")
	fig.tight_layout()
	_save_figure(fig, output_root / _filename(case, window, "continuum_qof_vs_g2", flow))


def _plot_continuum_extrapolation(bf, case, output_root, flow, observables, window, normalized, treatment="correlated"):
	_style()
	colors = {"p": plt.cm.YlOrRd(0.75), "c": plt.cm.YlGn(0.75), "r": plt.cm.PuBu(0.75), "s": plt.cm.Greys(0.75)}
	labels = {"p": "Wilson", "c": "clover", "r": "rectangle", "s": "Symanzik"}
	linestyles = {"p": "-", "c": "--", "r": ":", "s": "-."}
	fig, ax = plt.subplots(figsize=(6.0, 6.5))
	for obs in observables:
		g2_values = np.asarray(bf.g2s.get(flow, {}).get(obs, []), dtype=float)
		params = bf.cnt_fits.get(flow, {}).get(obs, [])
		if not len(g2_values):
			continue
		for target in (1.0, 2.0, 3.0, 4.0):
			idx = int(np.argmin(abs(g2_values - target)))
			g2 = float(g2_values[idx])
			fit_input = bf.continuum.fetch("inputs", (flow, obs, str(g2)))
			x = np.asarray(fit_input.x, dtype=float)
			y = np.asarray(fit_input.y, dtype=object)
			scale = g2**2 if normalized else 1.0
			tau0 = float(bf.continuum.metadata.get("tau0", 0.0))
			xfit = np.linspace(0.0, max(x), 250)
			yfit = np.asarray([bf.continuum.model.evaluate(value, params[idx]) for value in xfit], dtype=object) / scale
			ax.plot(xfit, gv.mean(yfit), color="black", linestyle=linestyles.get(obs), lw=1.3)
			ax.fill_between(xfit, gv.mean(yfit)-gv.sdev(yfit), gv.mean(yfit)+gv.sdev(yfit), color="black", alpha=0.08)
			ax.errorbar(x, gv.mean(y/scale), yerr=gv.sdev(y/scale), fmt="o", ms=5, capsize=4, color=colors.get(obs), alpha=0.9)
			for measured_time, fit_parameters in bf.ntrp_fits.get(flow, {}).get(obs, {}).items():
				t_measured = float(measured_time)
				t_nominal = t_measured - tau0
				if t_nominal <= 0 or window[0] <= t_nominal <= window[1] or not (window[0]-1.0 <= t_nominal <= window[1]+1.0):
					continue
				domain = bf.ntrp_nf[flow][obs][measured_time]
				if not (domain[0] <= g2 <= domain[-1]):
					continue
				y_hollow = (t_nominal/t_measured) * bf.interpolation.model.evaluate(g2, fit_parameters) / scale
				ax.errorbar(1.0/t_nominal, gv.mean(y_hollow), yerr=gv.sdev(y_hollow), fmt="o", ms=5, capsize=4, color=colors.get(obs), markerfacecolor="white", alpha=0.75)
			ax.text(max(x)*1.04, gv.mean(bf.continuum.model.evaluate(max(x), params[idx]) / scale), rf"$g^2={g2:.1f}$", fontsize=8)
	for obs in observables:
		ax.plot([], [], "o", color=colors.get(obs), label=labels.get(obs, obs))
	ax.axvline(0.0, color="black", linestyle=":", lw=1.2)
	ax.set_xlabel(r"$a^2/\tau$")
	ax.set_ylabel(r"$\beta_{\rm GF}(\tau,g_0^2)/g_{\rm GF}^4$" if normalized else r"$\beta_{\rm GF}(\tau,g_0^2)$")
	ax.set_xlim(-0.01, max(ax.get_xlim()[1], 0.36))
	ax.set_ylim((-0.080, 0.005) if normalized else (-0.68, 0.03))
	ax.grid(which="major", alpha=0.45); ax.minorticks_on(); ax.legend(frameon=False, ncol=max(1, len(observables)))
	continuum_label = "kernel-correlated continuum" if treatment == "correlated" else "diagonal uncorrelated continuum diagnostic"
	_watermark(ax, bf, case, window, f"{treatment} continuum extrapolation", continuum_label)
	fig.tight_layout()
	quantity = "betaGF_over_g4" if normalized else "betaGF"
	kind = f"{quantity}_{treatment}_continuum_extrapolation_whollow"
	_save_figure(fig, output_root / _filename(case, window, kind, flow))


def _continuum_snapshot(bf, flow, observables):
	return {
		obs: (np.asarray(bf.g2s.get(flow, {}).get(obs, []), dtype=float),
			np.asarray(copy.deepcopy(bf.betas.get(flow, {}).get(obs, [])), dtype=object))
		for obs in observables
	}


def _plot_diagonal_vs_correlated(bf, case, output_root, flow, observables, window, diagonal, correlated):
	"""Faithful adaptation of the sample's diagonal/correlated comparison panel."""
	_style()
	colors = {"p": plt.cm.YlOrRd(0.75), "c": plt.cm.YlGn(0.75), "s": plt.cm.Greys(0.75)}
	labels = {"p": "Wilson", "c": "clover", "s": "Symanzik"}
	fig, ax = plt.subplots(figsize=(8, 6))
	for obs in observables:
		for snapshot, linestyle, alpha, suffix in ((diagonal, "--", 0.13, "diagonal"), (correlated, "-", 0.25, "correlated")):
			g2, beta = snapshot[obs]
			if not len(g2):
				continue
			y = beta / g2**2
			mean, error = gv.mean(y), gv.sdev(y)
			ax.plot(g2, mean, color=colors[obs], linestyle=linestyle, lw=1.6,
				label=f"{labels[obs]} ({suffix})")
			ax.fill_between(g2, mean-error, mean+error, color=colors[obs], alpha=alpha, linewidth=0)
	ax.set_xlabel(r"$g^2_\mathrm{GF}$", fontsize=22)
	ax.set_ylabel(r"$\beta_\mathrm{GF}/g^4_\mathrm{GF}$", fontsize=22)
	ax.set_xlim(0.0, 5.5)
	ax.grid(which="major", linestyle="-", alpha=0.5); ax.grid(which="minor", linestyle="--", alpha=0.3); ax.minorticks_on()
	ax.legend(ncol=2, frameon=False, fontsize=10)
	_watermark(ax, bf, case, window, "diagonal vs correlated continuum", "diagonal diagnostic vs kernel-correlated result")
	fig.tight_layout(pad=0.15)
	_save_figure(fig, output_root / _filename(case, window, "diagonal_vs_correlated_betaGF_over_g4", flow))


def _plot_flowtime_correlation(bf, case, output_root, flow, obs, window, g2_test=2.0):
	_style()
	times = [t for t in sorted(bf.ntrp_fits.get(flow, {}).get(obs, {}), key=float) if window[0] <= float(t) <= window[1]]
	if len(times) < 2:
		return
	values = [bf.interpolation.model.evaluate(g2_test, bf.ntrp_fits[flow][obs][t]) for t in times]
	corr = gv.evalcorr(gv.gvar(values))
	fig, ax = plt.subplots(figsize=(6.5, 5.8))
	im = ax.imshow(corr, vmin=-1.0, vmax=1.0, origin="lower", aspect="equal")
	fig.colorbar(im, ax=ax, label="Correlation")
	labels = [f"{float(t):g}" for t in times]
	ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
	ax.set_yticks(np.arange(len(labels)), labels)
	ax.set_xlabel(r"$t/a^2$"); ax.set_ylabel(r"$t/a^2$")
	ax.set_title(rf"Flow-time correlation: {obs}, $g^2_{{\rm GF}}={g2_test:g}$")
	_watermark(ax, bf, case, window, f"flow-time correlation ({obs})")
	fig.tight_layout()
	_save_figure(fig, output_root / _filename(case, window, "flowtime_correlation_matrix", flow, obs, f"g2_{_tag(g2_test)}"))


def _plot_interpolation(bf, case, output_root, flow, observables, continuum_window):
	_style()
	tmin, tmax = continuum_window
	op_cmaps = {"p": plt.cm.YlOrRd, "c": plt.cm.YlGn, "r": plt.cm.PuBu, "s": plt.cm.Greys}
	op_labels = {"p": "Wilson", "c": "clover", "r": "rectangle", "s": "Symanzik"}
	norm = Normalize(vmin=tmin - 0.01, vmax=tmax + 0.01)
	fig, ax = plt.subplots(figsize=(8, 6))
	handles = []

	for observable in observables:
		times = [t for t in sorted(bf.ntrp_fits.get(flow, {}).get(observable, {}), key=float) if tmin <= float(t) <= tmax]
		if not times:
			continue
		indices = np.linspace(0, len(times) - 1, min(7, len(times)), dtype=int)
		for flow_time in [times[index] for index in np.unique(indices)]:
			x_grid, beta_grid, data = bf.interpolation_curve(flow, observable, flow_time)
			color = op_cmaps.get(observable, plt.cm.viridis)(0.30 + 0.65 * norm(float(flow_time)))
			x_mean = gv.mean(data.x)
			y_data = np.asarray(data.y, dtype=object) / np.asarray(data.x, dtype=object) ** 2
			y_grid = np.asarray(beta_grid, dtype=object) / np.asarray(x_grid) ** 2
			ax.errorbar(x_mean, gv.mean(y_data), yerr=gv.sdev(y_data), fmt="o", ms=5, capsize=3, color=color)
			ax.plot(x_grid, gv.mean(y_grid), color=color, lw=1.5)
			ax.fill_between(x_grid, gv.mean(y_grid) - gv.sdev(y_grid), gv.mean(y_grid) + gv.sdev(y_grid), color=color, alpha=0.16)
		handles.append(Line2D([0], [0], color=op_cmaps.get(observable, plt.cm.viridis)(0.65), marker="o", label=op_labels.get(observable, observable)))

	g2_reference = np.linspace(0.1, 5.5, 300)
	for loops, linestyle, label in ((1, "-", "1-loop univ"), (2, "--", "2-loop univ"), (3, "-.", "3-loop GF")):
		line, = ax.plot(g2_reference, bf.perturbative_beta_function(g2_reference, loops=loops) / g2_reference**2, color="gray", alpha=0.55, linestyle=linestyle, lw=1.4, label=label)
		handles.append(line)
	ax.set_xlabel(r"$g^2_{\mathrm{GF}}$")
	ax.set_ylabel(r"$\beta_{\mathrm{GF}}/g^4_{\mathrm{GF}}$")
	ax.set_xlim(0.0, 4.0); ax.set_ylim(-0.11, 0.0)
	ax.grid(which="major", linestyle="-", alpha=0.45)
	ax.grid(which="minor", linestyle="--", alpha=0.25)
	ax.minorticks_on()
	ax.legend(handles=handles, ncol=2, frameon=False)
	_watermark(ax, bf, case, continuum_window, "intermediate interpolation")
	fig.tight_layout(pad=0.15)
	_save_figure(fig, output_root / _filename(case, continuum_window, "interpolation_betaGF_over_g4_vs_g2", flow))


def _plot_continuum(bf, case, output_root, flow, observables, window, normalized=True):
	_style()
	op_colors = {"p": plt.cm.YlOrRd(0.75), "c": plt.cm.YlGn(0.75), "r": plt.cm.PuBu(0.75), "s": plt.cm.Greys(0.75)}
	op_labels = {"p": "Wilson", "c": "clover", "r": "rectangle", "s": "Symanzik"}
	fig, ax = plt.subplots(figsize=(7.0, 6.2))
	for observable in observables:
		if flow not in bf.g2s or observable not in bf.g2s[flow] or not bf.g2s[flow][observable]:
			continue
		g2_values, beta_values = bf.continuum_curve(flow, observable)
		scaled = np.asarray(beta_values, dtype=object) / np.asarray(g2_values) ** 2 if normalized else np.asarray(beta_values, dtype=object)
		means, errors = gv.mean(scaled), gv.sdev(scaled)
		color = op_colors.get(observable)
		ax.plot(g2_values, means, marker="o", ms=4, lw=1.5, color=color, label=op_labels.get(observable, observable))
		ax.fill_between(g2_values, means-errors, means+errors, color=color, alpha=0.22, linewidth=0)

	g2_reference = np.linspace(0.1, 5.5, 300)
	for loops, linestyle, label in ((1, "-", "1-loop univ"), (2, "--", "2-loop univ"), (3, "-.", "3-loop GF")):
		curve = bf.perturbative_beta_function(g2_reference, loops=loops)
		ax.plot(g2_reference, curve / g2_reference**2 if normalized else curve, color="gray", alpha=0.5, linestyle=linestyle, lw=1.3, label=label)
	ax.set_xlabel(r"$g^2_{\mathrm{GF}}$")
	ax.set_ylabel(r"$\beta_{\mathrm{GF}}/g^4_{\mathrm{GF}}$" if normalized else r"$\beta_{\mathrm{GF}}$")
	ax.set_xlim(0.0, 5.5)
	if normalized:
		ax.set_ylim(-0.080, 0.005)
	ax.grid(which="major", linestyle="-", alpha=0.45)
	ax.grid(which="minor", linestyle="--", alpha=0.25)
	ax.minorticks_on()
	ax.legend(frameon=False, ncol=2)
	_watermark(ax, bf, case, window, "continuum result")
	fig.tight_layout(pad=0.15)
	kind = "continuum_betaGF_over_g4_vs_g2" if normalized else "continuum_betaGF_vs_g2"
	_save_figure(fig, output_root / _filename(case, window, kind, flow))


def run_model_comparison(
	bf,
	interpolation_spec,
	output_root,
	flow="wilson",
	observables=("p", "c"),
	continuum_window=(2.0, 4.0),
	continuum_windows=None,
	g2_grid=(0.9, 4.9, 0.2),
	tau0=0.0,
	width=10.0,
):
	"""Run all three order-4 interpolations and every requested continuum window."""
	root = Path(output_root)
	root.mkdir(parents=True, exist_ok=True)
	windows = list(continuum_windows or [continuum_window])
	if continuum_window not in windows:
		windows.insert(0, continuum_window)
	mng2, mxg2, dg2 = g2_grid
	results = []

	for case in build_model_cases(bf, interpolation_spec, width=width):
		bf.iv_ntrp(fcn=case.spec.fcn, prior=case.spec.prior, p0=case.spec.p0, xerrors=case.spec.xerrors, v=0)
		interpolation_metrics = _quality_metrics(bf.quality_table("interpolation"))
		_plot_interpolation(bf, case, root, flow, observables, continuum_window)
		_plot_interpolation_quality(bf, case, root, flow, observables, continuum_window)

		for window in windows:
			# Sample-notebook diagonal fit is retained as a diagnostic plot only.
			bf.cnt_xtrp(
				mnt=window[0], mxt=window[1], mng2=mng2, mxg2=mxg2, dg2=dg2,
				tau0=tau0, error_mode="fit", cov_mode="diagonal", correlated=False, v=0,
			)
			diagonal_snapshot = _continuum_snapshot(bf, flow, observables)
			_plot_continuum_extrapolation(bf, case, root, flow, observables, window, normalized=False, treatment="diagonal")
			_plot_continuum_extrapolation(bf, case, root, flow, observables, window, normalized=True, treatment="diagonal")

			bf.cnt_xtrp(
				mnt=window[0], mxt=window[1], mng2=mng2, mxg2=mxg2, dg2=dg2,
				tau0=tau0, error_mode="fit", cov_mode="kernel", correlated=True, v=0,
			)
			correlated_snapshot = _continuum_snapshot(bf, flow, observables)
			continuum_metrics = _quality_metrics(bf.quality_table("continuum"))
			results.append({
				"model": case.name,
				"description": case.description,
				"order": 4,
				"tmin": window[0],
				"tmax": window[1],
				**{f"interpolation_{key}": value for key, value in interpolation_metrics.items()},
				**{f"continuum_{key}": value for key, value in continuum_metrics.items()},
			})
			_plot_continuum_quality(bf, case, root, flow, observables, window)
			_plot_continuum_extrapolation(bf, case, root, flow, observables, window, normalized=False, treatment="correlated")
			_plot_continuum_extrapolation(bf, case, root, flow, observables, window, normalized=True, treatment="correlated")
			_plot_diagonal_vs_correlated(bf, case, root, flow, observables, window, diagonal_snapshot, correlated_snapshot)
			_plot_continuum(bf, case, root, flow, observables, window, normalized=False)
			_plot_continuum(bf, case, root, flow, observables, window, normalized=True)
			for observable in observables:
				_plot_flowtime_correlation(bf, case, root, flow, observable, window)

	with (root / "order4_model_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
		writer = csv.DictWriter(stream, fieldnames=list(results[0]))
		writer.writeheader()
		writer.writerows(results)

	_style()
	labels = [f"{row['model']}\n[{row['tmin']:g},{row['tmax']:g}]" for row in results]
	x = np.arange(len(labels))
	fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
	axes[0].bar(x, [row["interpolation_mean_chi2_per_dof"] for row in results], color="steelblue")
	axes[0].axhline(1, color="black", linestyle="--", lw=1)
	axes[0].set_ylabel("interpolation mean chi2/dof")
	axes[1].bar(x, [row["continuum_mean_chi2_per_dof"] for row in results], color="darkorange")
	axes[1].axhline(1, color="black", linestyle="--", lw=1)
	axes[1].set_ylabel("continuum mean chi2/dof")
	axes[1].set_xticks(x, labels, rotation=65, ha="right")
	fig.text(0.99, 0.99,
		"Order 4; no TLN; finite-volume corrected; x-errors included; "
		"kernel-correlated continuum; all configured windows",
		ha="right", va="top", fontsize=9, color="dimgray")
	fig.tight_layout()
	_save_figure(fig, root / "order4_model_diagnostics")
	return results


def run_single_model(
	bf,
	interpolation_spec,
	output_root,
	model_name,
	flow="wilson",
	observables=("p", "c", "s"),
	continuum_window=(6.0, 8.0),
	g2_grid=(0.9, 4.9, 0.2),
	tau0=0.0,
	width=10.0,
):
	"""Run and plot exactly one interpolation ansatz.

	This is the one-model counterpart of :func:`run_model_comparison`.  It
	retains the sample notebook's diagonal continuum plots as diagnostics, then
	restores the kernel-correlated continuum result as the active result.  No
	other interpolation model is evaluated.
	"""
	root = Path(output_root)
	root.mkdir(parents=True, exist_ok=True)
	cases = {case.name: case for case in build_model_cases(bf, interpolation_spec, width=width)}
	if model_name not in cases:
		raise ValueError(f"unknown model {model_name!r}; choose one of {tuple(cases)}")
	case = cases[model_name]
	mng2, mxg2, dg2 = g2_grid

	bf.iv_ntrp(fcn=case.spec.fcn, prior=case.spec.prior, p0=case.spec.p0,
		xerrors=case.spec.xerrors, v=0)
	interpolation_metrics = _quality_metrics(bf.quality_table("interpolation"))
	_plot_interpolation(bf, case, root, flow, observables, continuum_window)
	_plot_interpolation_quality(bf, case, root, flow, observables, continuum_window)

	bf.cnt_xtrp(
		mnt=continuum_window[0], mxt=continuum_window[1],
		mng2=mng2, mxg2=mxg2, dg2=dg2, tau0=tau0,
		error_mode="fit", cov_mode="diagonal", correlated=False, v=0,
	)
	diagonal_snapshot = _continuum_snapshot(bf, flow, observables)
	_plot_continuum_extrapolation(bf, case, root, flow, observables,
		continuum_window, normalized=False, treatment="diagonal")
	_plot_continuum_extrapolation(bf, case, root, flow, observables,
		continuum_window, normalized=True, treatment="diagonal")

	bf.cnt_xtrp(
		mnt=continuum_window[0], mxt=continuum_window[1],
		mng2=mng2, mxg2=mxg2, dg2=dg2, tau0=tau0,
		error_mode="fit", cov_mode="kernel", correlated=True, v=0,
	)
	correlated_snapshot = _continuum_snapshot(bf, flow, observables)
	continuum_metrics = _quality_metrics(bf.quality_table("continuum"))
	_plot_continuum_quality(bf, case, root, flow, observables, continuum_window)
	_plot_continuum_extrapolation(bf, case, root, flow, observables,
		continuum_window, normalized=False, treatment="correlated")
	_plot_continuum_extrapolation(bf, case, root, flow, observables,
		continuum_window, normalized=True, treatment="correlated")
	_plot_diagonal_vs_correlated(bf, case, root, flow, observables,
		continuum_window, diagonal_snapshot, correlated_snapshot)
	_plot_continuum(bf, case, root, flow, observables, continuum_window, normalized=False)
	_plot_continuum(bf, case, root, flow, observables, continuum_window, normalized=True)
	for observable in observables:
		_plot_flowtime_correlation(bf, case, root, flow, observable, continuum_window)

	row = {
		"model": case.name,
		"description": case.description,
		"order": 4,
		"tmin": continuum_window[0],
		"tmax": continuum_window[1],
		**{f"interpolation_{key}": value for key, value in interpolation_metrics.items()},
		**{f"continuum_{key}": value for key, value in continuum_metrics.items()},
	}
	with (root / f"{case.name}_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
		writer = csv.DictWriter(stream, fieldnames=list(row))
		writer.writeheader()
		writer.writerow(row)
	return row
