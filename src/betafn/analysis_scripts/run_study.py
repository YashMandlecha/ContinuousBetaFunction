#!/usr/bin/env python
"""Run declared variation studies of the full production analysis, locally.

Examples (from anywhere; uses the interpreter you start it with):

    ~/jupyter-env/bin/python src/betafn/analysis_scripts/run_study.py --list
    ~/jupyter-env/bin/python src/betafn/analysis_scripts/run_study.py --groups pole_scale time_spacing --validate-only
    ~/jupyter-env/bin/python src/betafn/analysis_scripts/run_study.py --groups pole_scale time_spacing
    ~/jupyter-env/bin/python src/betafn/analysis_scripts/collect_study.py

Each run is one complete, unmodified execution of the notebook's code cells
(``betafn.run_configurable_analysis``) with only the declared overrides from
``studies.py``. The notebook is copied ONCE per study into the study folder
(``pipeline_notebook.ipynb``) and every run executes that frozen copy, so
editing or running ``nf4_notebook.ipynb`` meanwhile changes nothing here.

All outputs stay inside ``analysis_scripts/results/<normalization>/``:
prepared data, fit outputs, t0 checkpoints and run records. Nothing is written
to the notebook's own output, prepared-data, checkpoint or run-record folders.
Only blinded Lambda/alpha_s values are produced (same production blinds as the
notebook, so differences between runs are meaningful).

Runs execute one after another (memory: one full analysis at a time). A run
whose ``CONFIGURABLE_RUN_COMPLETE.json`` exists with the same overrides and
pipeline snapshot is skipped, so an interrupted study resumes where it stopped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BETAFN = HERE.parent
SRC = BETAFN.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import studies  # noqa: E402

NOTEBOOK = BETAFN / 'nf4_notebook.ipynb'
RESULTS = HERE / 'results'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study_root(normalization):
    return RESULTS / normalization


def freeze_notebook(root, refresh=False):
    """Copy the maintained notebook once; every run of this study uses the copy."""
    snapshot = root / 'pipeline_notebook.ipynb'
    if snapshot.is_file() and not refresh:
        return snapshot
    root.mkdir(parents=True, exist_ok=True)
    temporary = snapshot.with_suffix('.ipynb.tmp')
    shutil.copy2(NOTEBOOK, temporary)
    json.loads(temporary.read_text())  # must be a complete notebook, not a half-saved one
    temporary.replace(snapshot)
    (root / 'pipeline_notebook.json').write_text(json.dumps({
        'source': str(NOTEBOOK), 'sha256': sha256(snapshot),
        'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S %Z')}, indent=2) + '\n')
    return snapshot


def run_paths(root, label):
    base = root / label
    return dict(base=base, output=base / 'output', config=base / 'config.json',
                log=base / 'run.log', status=base / 'status.json')


def run_config(root, label, normalization):
    paths = run_paths(root, label)
    config = studies.overrides(normalization, label)
    # Keep every file this run writes inside its own folder; the t0 checkpoints of
    # all runs of this study share one folder (distinct content-hash keys).
    config['PREPARATION_OUTPUT_ROOT'] = str(paths['base'] / 'prepared')
    config['RUN_RECORD_ROOT'] = str(paths['base'] / 'run_records')
    config['CHIRAL_SCALE_CACHE_ROOT'] = str(root / 'chiral_scale_checkpoints')
    return config


def completed(paths, config, snapshot_sha):
    marker = paths['output'] / 'CONFIGURABLE_RUN_COMPLETE.json'
    if not (marker.is_file() and paths['status'].is_file()):
        return False
    status = json.loads(paths['status'].read_text())
    return (status.get('state') == 'complete' and status.get('config') == config
            and status.get('pipeline_sha256') == snapshot_sha
            and json.loads(marker.read_text()).get('notebook_sha256') == snapshot_sha)


def execute(label, normalization, snapshot, root, *, workers, threads, validate_only):
    paths = run_paths(root, label)
    paths['base'].mkdir(parents=True, exist_ok=True)
    config = run_config(root, label, normalization)
    snapshot_sha = sha256(snapshot)
    if not validate_only and completed(paths, config, snapshot_sha):
        print(f'[skip] {label}: already complete with the same settings', flush=True)
        return True
    paths['config'].write_text(json.dumps(config, indent=2) + '\n')
    command = [sys.executable, '-m', 'betafn.run_configurable_analysis',
               '--notebook', str(snapshot), '--config', str(paths['config']),
               '--output-dir', str(paths['output']), '--workers', str(workers)]
    if validate_only:
        command.append('--validate-only')
    env = dict(os.environ)
    env['PYTHONPATH'] = str(SRC) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('MPLBACKEND', 'Agg')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(name, str(threads))  # process pools x BLAS threads must not oversubscribe
    started = time.time()
    status = dict(label=label, normalization=normalization, state='running', config=config,
                  pipeline_sha256=snapshot_sha, command=command, workers=workers,
                  started=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    if not validate_only:
        paths['status'].write_text(json.dumps(status, indent=2) + '\n')
    print(f'[run ] {label}: {"validate" if validate_only else "full run"}; log {paths["log"]}', flush=True)
    with paths['log'].open('w') as log:
        result = subprocess.run(command, cwd=str(SRC), env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    ok = result.returncode == 0
    if validate_only:
        print(f'[{"ok  " if ok else "FAIL"}] {label}: validation {"passed" if ok else "failed"} '
              f'({elapsed:.0f} s)' + ('' if ok else f'; see {paths["log"]}'), flush=True)
        return ok
    status.update(state='complete' if ok else 'failed', returncode=result.returncode,
                  elapsed_seconds=elapsed, finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    paths['status'].write_text(json.dumps(status, indent=2) + '\n')
    print(f'[{"done" if ok else "FAIL"}] {label}: {elapsed / 60:.1f} min'
          + ('' if ok else f'; last lines of {paths["log"]}:'), flush=True)
    if not ok:
        print(''.join(paths['log'].read_text().splitlines(keepends=True)[-25:]), flush=True)
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--normalization', default='tln', choices=sorted(studies.NORMALIZATIONS))
    parser.add_argument('--groups', nargs='+', default=sorted(studies.GROUPS),
                        help='variation groups (default: all); the baseline always runs first')
    parser.add_argument('--only', nargs='+', help='run only these labels (e.g. baseline pole_scale_4)')
    parser.add_argument('--workers', type=int, default=8,
                        help='process-pool workers per stage (default 8, as the notebook t0 fit; '
                             'worker counts do not change results)')
    parser.add_argument('--threads', type=int, default=1, help='BLAS threads per process (default 1)')
    parser.add_argument('--validate-only', action='store_true',
                        help='compile all cells and check every configuration; no data analysis')
    parser.add_argument('--refresh-notebook', action='store_true',
                        help='re-copy nf4_notebook.ipynb (completed runs then no longer match and rerun)')
    parser.add_argument('--keep-going', action='store_true', help='continue after a failed run')
    parser.add_argument('--list', action='store_true', help='show the declared runs and exit')
    args = parser.parse_args(argv)

    run_labels = studies.labels(args.groups)
    if args.only:
        unknown = set(args.only) - set(run_labels)
        if unknown:
            parser.error(f'labels not in the selected groups: {sorted(unknown)}')
        run_labels = [label for label in run_labels if label in args.only]
    if args.list:
        for label in run_labels:
            print(f'{label:20s} {json.dumps(studies.overrides(args.normalization, label))}')
        return 0
    root = study_root(args.normalization)
    snapshot = freeze_notebook(root, refresh=args.refresh_notebook)
    print(f'Study: {root}\nPipeline snapshot: {snapshot} (sha256 {sha256(snapshot)[:12]})\n'
          f'Runs: {", ".join(run_labels)}', flush=True)
    failures = []
    for label in run_labels:
        ok = execute(label, args.normalization, snapshot, root, workers=args.workers,
                     threads=args.threads, validate_only=args.validate_only)
        if not ok:
            failures.append(label)
            if not args.keep_going:
                break
    if failures:
        print(f'Failed: {", ".join(failures)}', flush=True)
        return 1
    print('All requested runs ' + ('validated.' if args.validate_only else 'complete. Next: collect_study.py'), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
