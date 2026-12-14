"""Prospective blinding helpers for reported Lambda-parameter results.

The blinding factor is deliberately stored outside the repository.  Analysis
code must fail closed when the secret is missing so that an apparently final,
unblinded Lambda plot cannot be produced by accident.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path


BLINDING_FILE_ENV = "BETAFN_LAMBDA_BLINDING_FILE"
DEFAULT_BLINDING_FILE = (
    Path.home() / ".config" / "continuous-betafn" / "lambda_blinding_factor"
)
LOWER_FACTOR_BOUND = 0.6
UPPER_FACTOR_BOUND = 1.4
SHARED_BLIND_FILE_ENV = "BETAFN_SHARED_LAMBDA_BLIND_FILE"
DEFAULT_SHARED_BLIND_FILE = (
    Path.home() / ".config" / "continuous-betafn" / "shared-production" / "lambda.blind"
)


def open_shared_lambda_blind(path=None, *, expected_identity=None):
    """Open an EXISTING comparison blind; never create or change its seed.

    Uses the locally included PersistentBlind protocol unchanged from
    GradientFlowRGToolkit revision 4a1a6b0. Its constructor validates the
    owner-only seed and matching public identity. No secret/factor accessor
    is provided and no fallback to the legacy CBF factor is made here.
    """
    from ._analysis_engine.lambda_parameter.blinding import PersistentBlind, BlindingError
    configured = path if path is not None else os.environ.get(SHARED_BLIND_FILE_ENV) or DEFAULT_SHARED_BLIND_FILE
    destination = Path(configured).expanduser().absolute()
    if not destination.is_file() or not destination.with_name(destination.name + '.identity').is_file():
        raise BlindingError("Shared production blinding pair is missing; no replacement or legacy blind will be used")
    blind = PersistentBlind(destination)  # explicitly NOT open_or_create
    if expected_identity is not None and blind.identity != expected_identity:
        raise BlindingError("Shared blind identity differs from the declared comparison identity")
    return blind


def initialize_shared_production_blind(directory=None):
    """Explicit one-time setup, authorized by the user; never called by fitting.

    Create/reopen one PersistentBlind and prepare an owner-only sharing bundle.
    Seed operations stay opaque: only paths and the PUBLIC identity are returned.
    Repeated setup preserves the same seed. A missing existing seed/marker
    fails through the protected protocol rather than silently reblinding.
    """
    import stat
    import zipfile
    from ._analysis_engine.lambda_parameter.blinding import PersistentBlind, BlindingError
    folder=Path(directory).expanduser().absolute() if directory is not None else DEFAULT_SHARED_BLIND_FILE.parent
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    info=folder.stat()
    if folder.is_symlink() or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)&0o077:
        raise BlindingError('Production blind directory must be owner-only and not a symbolic link')
    seed=folder/'lambda.blind'
    archive=folder/'production-blind-share.zip'
    if archive.exists() and not seed.is_file():
        raise BlindingError('Production seed is missing; restore the existing private bundle instead of generating a new blind')
    blind=PersistentBlind.open_or_create(seed)
    marker=seed.with_name(seed.name+'.identity')
    readme=f'''Shared production blind for Lambda and alpha_s comparisons

PUBLIC BLIND ID: {blind.identity}

This bundle contains lambda.blind, lambda.blind.identity and this README.
It establishes a NEW common production blind, not the toolkit's previous blind.
Both analyses must recompute Lambda and derived alpha_s with this same pair.
Reuse existing continuum fits and physical scale fits when their inputs match.
Do not rescale old alpha_s values. Do not generate another seed.

Store/extract in a private directory, outside Git, with directory mode 700
and both files mode 600. Keep a private backup and share this bundle privately.
Never print the seed or factor. Only the public ID is for ordinary discussion.

Toolkit use (GradientFlowRGToolkit protocol, revision 4a1a6b0):
    from pathlib import Path
    from gfrgtoolkit.lambda_parameter import PersistentBlind
    blind = PersistentBlind(Path('/private/directory/lambda.blind'))
    assert blind.identity == '{blind.identity}'
Pass this blind to LambdaParameter(blind=blind, ...).
GF and MSbar must carry this ID. Compute alpha_s from that blinded Lambda;
do not apply a second factor directly to alpha_s.

ContinuousBetaFunction notebook uses this pair through SHARED_LAMBDA_BLIND_FILE.
The numeric factor is never included in this README or scientific results.
'''
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist())!={'lambda.blind','lambda.blind.identity','README.txt'}:
                raise BlindingError('Existing production share bundle has unexpected members')
            if bundle.read('lambda.blind.identity').decode().strip()!=blind.identity:
                raise BlindingError('Existing production share bundle has another blind identity')
        if stat.S_IMODE(archive.stat().st_mode)&0o077:
            raise BlindingError('Production share bundle must be owner-only')
    else:
        fd=os.open(archive,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as stream:
            with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(seed,'lambda.blind')
                bundle.write(marker,'lambda.blind.identity')
                entry=zipfile.ZipInfo('README.txt');entry.create_system=3
                entry.external_attr=(stat.S_IFREG|0o600)<<16
                bundle.writestr(entry,readme)
    return dict(identity=blind.identity,seed_file=seed,identity_file=marker,share_bundle=archive)


def lambda_blinding_file() -> Path:
    """Return the repo-external path containing the Lambda blinding factor."""
    configured = os.environ.get(BLINDING_FILE_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_BLINDING_FILE


def load_lambda_blinding_factor() -> float:
    """Load and validate the secret factor without displaying it."""
    path = lambda_blinding_file()
    try:
        factor = float(path.read_text(encoding="utf-8").strip())
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Lambda blinding secret is missing. Have the blinding custodian "
            f"install it at {path} or set {BLINDING_FILE_ENV}. Refusing to "
            "produce unblinded Lambda output."
        ) from exc
    except ValueError as exc:
        raise RuntimeError("Lambda blinding secret is not a valid number") from exc

    if not LOWER_FACTOR_BOUND <= factor <= UPPER_FACTOR_BOUND:
        raise RuntimeError("Lambda blinding factor lies outside its allowed range")
    if math.isclose(factor, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("Lambda blinding factor must not equal one")
    return factor


def blind_lambda_estimate(estimate: dict) -> dict:
    """Return an estimate whose reported GF and MSbar values are blinded.

    A single positive factor multiplies both schemes and all three uncertainty
    curves.  Consequently the MSbar/GF conversion ratio, relative errors, and
    comparisons among fit choices are preserved.  The factor itself is never
    added to the returned object.
    """
    if estimate.get("blinded") or estimate.get("lambda_values_blinded"):
        raise ValueError("Lambda estimate is already blinded")
    factor = load_lambda_blinding_factor()
    # Public reports must not retain private integral/normalization fields.
    public_metadata = (
        "reference_g2", "switch_g2", "blend_window", "match_window",
        "lambda_msbar_over_lambda_gf",
    )
    blinded = {key: estimate[key] for key in public_metadata if key in estimate}
    for key in ("lambda_gf_over_mu", "lambda_msbar_over_mu"):
        value = estimate[key]
        blinded[key] = (
            {label: factor * entry for label, entry in value.items()}
            if isinstance(value, Mapping) else factor * value
        )
    blinded["blinded"] = True
    return blinded


def add_blinded_watermark(fig) -> None:
    """Place a prominent diagonal blinding mark on a Matplotlib figure."""
    fig.text(
        0.5,
        0.5,
        "BLINDED",
        ha="center",
        va="center",
        rotation=30,
        fontsize=64,
        fontweight="bold",
        color="crimson",
        alpha=0.16,
        zorder=1000,
    )
