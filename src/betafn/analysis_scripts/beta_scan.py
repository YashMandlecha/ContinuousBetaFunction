#!/usr/bin/env python
"""Fast beta-fit scans (joint compactified fit + blinded Lambda), locally.

    ~/jupyter-env/bin/python src/betafn/analysis_scripts/beta_scan.py --list
    ~/jupyter-env/bin/python src/betafn/analysis_scripts/beta_scan.py --normalization one-loop --scan eb_gamma2
    ~/jupyter-env/bin/python src/betafn/analysis_scripts/beta_scan.py --normalization one-loop --scan smooth --only N8_c8_s0.1

The data are processed once per invocation with the study's frozen notebook
(results/<normalization>/pipeline_notebook.ipynb, the same snapshot as
run_study.py) and its baseline overrides from studies.py. Every configuration
of the scan then runs the notebook's own joint fit (with its Birge second pass)
and blinded Lambda integral. Results: results/<normalization>/beta_scan/<scan>/
<label>.json and summary.csv/summary.md. Completed configurations are skipped,
so an interrupted scan resumes. Only blinded Lambda values are written.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BETAFN = HERE.parent
SRC = BETAFN.parent
for path in (str(SRC), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)
import beta_scans  # noqa: E402
import studies  # noqa: E402
from run_study import freeze_notebook, study_root, sha256  # noqa: E402

STOP_AFTER = 'c1e4668c'  # control cell that builds the configuration; everything before is data preparation


def prepare(normalization, workers, scan_root, preparation='production'):
    """Execute the frozen notebook up to the fit configuration; return its namespace."""
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from betafn import run_configurable_analysis as rca
    root = study_root(normalization)
    snapshot = freeze_notebook(root)
    overrides = studies.merge(studies.overrides(normalization, 'baseline'), beta_scans.PREPARATIONS[preparation])
    prep = scan_root / '_prepared'
    overrides.update({
        'RUN_CHIRAL_SCALE_REFIT': False, 'RUN_ALL_VOLUME_STATISTICS': False,
        'RUN_LAMBDA_SYSTEMATICS': False, 'RUN_PRESENTATION_PLOTS': False,
        'RECORD_NOTEBOOK_RUNS': False,
        'PREPARATION_OUTPUT_ROOT': prep / 'prepared', 'RUN_RECORD_ROOT': prep / 'run_records',
        'CHIRAL_SCALE_CACHE_ROOT': prep / 'chiral_scale_checkpoints',
        'COMPACTIFIED_OUTPUT_ROOT': prep / 'output',
    })
    for key in rca.PATH_OPTIONS & overrides.keys():
        overrides[key] = Path(overrides[key]).resolve()
    def as_tuple(v):
        return tuple(as_tuple(x) for x in v) if isinstance(v, list) else v
    for name in ('COMPACTIFIED_OPTIONS', 'AUTOCORRELATION_OPTIONS'):
        if isinstance(overrides.get(name), dict):
            overrides[name] = {k: as_tuple(v) for k, v in overrides[name].items()}
    workers, cpu_budget = rca.resolve_workers(workers)
    for name in ('HYBRID_MAX_WORKERS', 'HYBRID_CONTINUUM_WORKERS', 'CHIRAL_SCALE_WORKERS'):
        overrides.setdefault(name, workers)
    overrides.setdefault('COMPACTIFIED_OPTIONS', {})
    overrides['COMPACTIFIED_OPTIONS'].setdefault('workers', workers)
    notebook = json.loads(snapshot.read_bytes())
    prepared = rca.compile_cells(notebook, overrides)
    namespace = {'__name__': '__main__', '_RUN_OVERRIDES': overrides, '_VALIDATE_ONLY': False, '_BATCH_MODE': True}
    cwd = Path.cwd()
    os.chdir(rca.NOTEBOOK.parent)
    try:
        for cell_id, code in prepared:
            print(f'[CELL START] {cell_id}', flush=True)
            exec(code, namespace)
            if cell_id == rca.CONTROL_IDS[0]:
                plt.rcParams.update({'text.usetex': False, 'font.serif': ['DejaVu Serif']})
                plt.show = lambda *a, **k: None
            plt.close('all')
            if cell_id == STOP_AFTER:
                rca.apply_worker_budget(namespace, workers, cpu_budget)
                break
    finally:
        os.chdir(cwd)
    if namespace.get('ANALYSIS_METHOD') != 'compactified':
        raise RuntimeError('beta scans need ANALYSIS_METHOD="compactified"')
    return namespace, snapshot


def _float(x):
    import gvar as gv
    return float(gv.mean(x)), float(gv.sdev(x))


def run_configuration(ns, label, spec):
    import gvar as gv
    import numpy as np
    from betafn.toolkit_analysis import make_joint_configuration, run_joint_analysis, toolkit_lambda_results
    from betafn._analysis_engine.lambda_parameter import ContinuumBetaFunctions
    from betafn.blinding import open_shared_lambda_blind
    spec = dict(spec)
    windows = tuple(tuple(w) for w in spec.pop('windows', ns['COMPACTIFIED_FLOW_WINDOWS']))
    options = {**ns['COMPACTIFIED_OPTIONS'],
               **{k: (tuple(v) if isinstance(v, list) else v) for k, v in spec.items()}}
    record = dict(label=label, overrides=spec, windows=windows,
                  options={k: v for k, v in options.items() if isinstance(v, (int, float, str, bool, tuple, type(None)))})
    started = time.time()
    try:
        configuration = make_joint_configuration(ns['toolkit'], windows=windows, flow=ns['FLOW'],
                                                 operators=ns['OBSERVABLES'], **options)
        result = run_joint_analysis(ns['bf'], ns['toolkit'], configuration, flow=ns['FLOW'],
                                    operators=ns['OBSERVABLES'], couplings=ns['COUPLINGS'],
                                    birge_second_pass=ns.get('JOINT_BIRGE_SECOND_PASS', False))
        record['fit_seconds'] = time.time() - started
        birge = getattr(result, 'birge', None)
        record['birge'] = birge
        curves = {}
        for curve in result.curves:
            member = curve.members[0]
            q = member.evidence.quality
            hyper = dict(member.evidence.hyperparameters or ())
            means = np.asarray(member.evidence.means, float)
            curves[curve.observable] = dict(
                weights=[float(w) for w in curve.weights], members=len(curve.members),
                loss=float(q.statistic), expected=float(q.expected_statistic),
                loss_over_expected=float(q.normalized_statistic), Q=float(q.q_value),
                hyperparameters={k: float(v) for k, v in hyper.items()},
                parameter_means=means.tolist(),
                model=repr(member.bound.model)[:400],
                member_table=[dict(
                    degree=getattr(m.bound.model.continuum, 'degree', None),
                    pole_scale=getattr(m.bound.model.continuum, 'pole_scale', None),
                    window=list(m.window), weight=float(w),
                    loss_over_expected=float(m.evidence.quality.normalized_statistic),
                    Q=float(m.evidence.quality.q_value),
                    prior_width=dict(m.evidence.hyperparameters or ()).get('prior_width'),
                    solutions=dict(m.evidence.hyperparameters or ()).get('hyperparameter_solutions'))
                    for m, w in zip(curve.members, curve.weights)])
        record['curves'] = curves
        blind = open_shared_lambda_blind(ns.get('SHARED_LAMBDA_BLIND_FILE'),
                                         expected_identity=ns.get('SHARED_LAMBDA_BLIND_ID'))
        functions = ContinuumBetaFunctions.from_joint(result, uv_region='all', minimum_uv_loops=2)
        _, lam = toolkit_lambda_results(result, reference_g2=ns['G2_T0'],
                                        tolerance=ns['COMPACTIFIED_LAMBDA_TOLERANCE'],
                                        functions=functions, blind=blind)
        record['lambda_blinded'] = {op: dict(zip(('mean', 'sd'), _float(out.gradient_flow.value)),
                                             blind_id=out.gradient_flow.blind_id)
                                    for op, out in lam.items()}
        record['status'] = 'ok'
    except Exception as error:  # a failed configuration is a result, not a crash
        record['status'] = 'failed'
        record['error'] = f'{type(error).__name__}: {error}'
        record['traceback'] = traceback.format_exc()[-4000:]
    record['seconds'] = time.time() - started
    return record


def summarize(scan_root):
    rows = []
    for path in sorted(scan_root.glob('*.json')):
        r = json.loads(path.read_text())
        for op in ('c', 'p', 's'):
            curve = (r.get('curves') or {}).get(op, {})
            lam = (r.get('lambda_blinded') or {}).get(op, {})
            hyper = curve.get('hyperparameters', {})
            first = {row['observable']: row for row in ((r.get('birge') or {}).get('first_pass') or [])}
            rows.append(dict(
                label=r['label'], operator=op, status=r['status'],
                lambda_blinded=lam.get('mean'), lambda_sd=lam.get('sd'),
                lambda_rel_percent=(100 * lam['sd'] / lam['mean'] if lam else None),
                first_pass_loss_over_E=first.get(op, {}).get('loss_over_expected'),
                loss_over_E=curve.get('loss_over_expected'), Q=curve.get('Q'),
                **{k: hyper.get(k) for k in ('taylor_width', 'taylor_decay', 'prior_width', 'prior_decay')},
                boundary=hyper.get('hyperparameter_boundary_solution'),
                solutions=hyper.get('hyperparameter_solutions'),
                engine=r.get('engine'),
                error=(r.get('error') or '')[:300]))
    if not rows:
        return
    with (scan_root / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    def fmt(v, f='{:.4g}'):
        return '' if v is None else (f.format(v) if isinstance(v, float) else str(v))
    current = engine_fingerprint()
    lines = [f'Engine of this summary: {current}; rows marked * were computed with older engine code.', '',
             '| run | op | status | sqrt(8t0)Lambda (blinded) | rel. % | 1st-pass loss/E | loss/E | Q | taylor_w | prior_w | prior_decay | boundary | solutions |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        lam = '' if row['lambda_blinded'] is None else f"{row['lambda_blinded']:.4f}({1e4*row['lambda_sd']:.0f})"
        stale = '*' if row['engine'] != current else ''
        lines.append(f"| {row['label']}{stale} | {row['operator']} | {row['status']} | {lam} | {fmt(row['lambda_rel_percent'], '{:.2f}')} | "
                     f"{fmt(row['first_pass_loss_over_E'], '{:.2f}')} | {fmt(row['loss_over_E'], '{:.2f}')} | {fmt(row['Q'], '{:.3f}')} | "
                     f"{fmt(row['taylor_width'])} | {fmt(row['prior_width'])} | {fmt(row['prior_decay'])} | {fmt(row['boundary'])} | {fmt(row['solutions'])} |")
    failed = [json.loads(p.read_text()) for p in sorted(scan_root.glob('*.json'))]
    failed = [r for r in failed if r['status'] != 'ok']
    if failed:
        lines += ['', 'Failures:'] + [f"- {r['label']}: {r['error'][:400]}" for r in failed]
    (scan_root / 'summary.md').write_text('\n'.join(lines) + '\n')


def main(argv=None):
    engine_fingerprint()  # label results with the code loaded now
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--normalization', choices=sorted(studies.NORMALIZATIONS), default='one-loop')
    parser.add_argument('--scan', nargs='+', choices=sorted(beta_scans.SCANS))
    parser.add_argument('--only', nargs='*', help='run only these configuration labels')
    parser.add_argument('--preparation', choices=sorted(beta_scans.PREPARATIONS), default='production',
                        help='reprocess the data with these preparation overrides first')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--summarize', action='store_true', help='only rebuild summary.csv/md')
    args = parser.parse_args(argv)
    if args.list:
        for name, configs in beta_scans.SCANS.items():
            print(f'{name}: ' + ', '.join(configs))
        return 0
    if not args.scan:
        parser.error('--scan is required')
    snapshot = freeze_notebook(study_root(args.normalization))
    plan = []  # (scan, scan_root, label, spec)
    for scan in args.scan:
        scan_root = base_root(args) / scan
        scan_root.mkdir(parents=True, exist_ok=True)
        if args.summarize:
            summarize(scan_root); continue
        configs = beta_scans.SCANS[scan]
        labels = [l for l in (args.only or list(configs)) if l in configs]
        if args.only and not labels:
            continue
        for label in labels:
            path = scan_root / f'{label}.json'
            if path.is_file():
                old = json.loads(path.read_text())
                # A failure of the analysis itself (no admissible fit/prior) is a result;
                # any other failure (a script or environment error) is retried.
                settled = old.get('status') == 'ok' or str(old.get('error', '')).startswith(
                    ('FitError', 'ConfigurationError', 'EmpiricalBayesError'))
                if settled and old.get('overrides') == configs[label] and old.get('snapshot_sha256') == sha256(snapshot) \
                        and old.get('engine') == engine_fingerprint():
                    print(f'[skip] {scan}/{label}: done ({old["status"]})', flush=True)
                    continue
            plan.append((scan, scan_root, label, configs[label]))
    if args.summarize or not plan:
        return 0
    if args.only:
        known = {l for s in args.scan for l in beta_scans.SCANS[s]}
        unknown = set(args.only) - known
        if unknown:
            parser.error(f'unknown labels {sorted(unknown)}')
    ns, snapshot = prepare(args.normalization, args.workers, base_root(args), args.preparation)
    for scan, scan_root, label, spec in plan:
        print(f'[scan] {scan}/{label} ...', flush=True)
        record = run_configuration(ns, label, spec)
        record.update(snapshot_sha256=sha256(snapshot), engine=engine_fingerprint(),
                      normalization=args.normalization, scan=scan, preparation=args.preparation,
                      preparation_overrides=beta_scans.PREPARATIONS[args.preparation])
        (scan_root / f'{label}.json').write_text(json.dumps(record, indent=2, default=str) + '\n')
        status = record['status'] if record['status'] == 'ok' else 'FAILED: ' + record['error'][:200]
        print(f'[scan] {scan}/{label}: {status} ({record["seconds"]:.0f} s)', flush=True)
        summarize(scan_root)
    return 0


def base_root(args):
    root = study_root(args.normalization) / 'beta_scan'
    return root if args.preparation == 'production' else root / f'prep_{args.preparation}'


_ENGINE_FINGERPRINT = None


def engine_fingerprint():
    """Hash of the fit-relevant engine files: a configuration reruns when they change.

    Taken once, when first called (at start-up, before any fit), so a record is
    labelled with the code this process loaded even if the files change later.
    """
    global _ENGINE_FINGERPRINT
    if _ENGINE_FINGERPRINT is None:
        _ENGINE_FINGERPRINT = _hash_engine()
    return _ENGINE_FINGERPRINT


def _hash_engine():
    import hashlib
    digest = hashlib.sha256()
    for name in ('fitting/empirical_bayes.py', 'fitting/compactified.py', 'fitting/joint.py',
                 'fitting/_uncorrelated_joint.py'):
        digest.update((BETAFN / '_analysis_engine' / name).read_bytes())
    digest.update((BETAFN / 'toolkit_analysis.py').read_bytes())
    return digest.hexdigest()[:16]


if __name__ == '__main__':
    raise SystemExit(main())
