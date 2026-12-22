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
    _OPEN_BLINDS[blind.identity] = blind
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


# ---------------------------------------------------------------------------
# Separate additive alpha_s blind (local decision, 18 December 2026).
#
# Lambda keeps the shared multiplicative PersistentBlind above.  alpha_s is
# no longer "blinded by inheritance" through the nonlinear running of a
# blinded Lambda.  Instead, a protected route evaluates the complete physical
# chain (conversion, four-flavour running, bottom matching, five-flavour
# running) on the TRUE Lambda and adds one secret constant offset to every
# reported alpha_s value.  Consequences, all deliberate:
#   * absolute alpha_s uncertainties, covariances with every source and all
#     error budgets are exactly the physical ones (a constant shift has zero
#     derivative);
#   * Lambda and alpha_s are blinded by independent secrets, so the pair of
#     blinded values does not determine either secret;
#   * fractional alpha_s precision uses the blinded denominator and so differs
#     from the physical one by at most |offset|/alpha_s (a few per cent).
# Reference: Klein and Roodman, Annu. Rev. Nucl. Part. Sci. 55 (2005) 141,
# doi:10.1146/annurev.nucl.55.090704.151521 (hidden-offset blinding).
# ---------------------------------------------------------------------------
SHARED_ALPHA_BLIND_FILE_ENV = "BETAFN_SHARED_ALPHA_BLIND_FILE"
DEFAULT_SHARED_ALPHA_BLIND_FILE = DEFAULT_SHARED_BLIND_FILE.with_name("alpha_s.blind")
# Public, declared range of the additive alpha_s(MZ) offset.  It is wide
# compared with the expected precision (~1e-3) and with the spread of world
# determinations, so neither can be compared before unblinding.
ALPHA_OFFSET_RANGE: tuple[float, float] = (-0.006, 0.006)
_ALPHA_MAGIC = b"BETAFN-ALPHA-S-BLIND\x01"
ALPHA_RELEASE_PHRASE = "I explicitly choose to unblind alpha_s."

# Process-local registry: calculation plans carry only PUBLIC identities (so
# they remain JSON-serialisable and survive dataclasses.replace); the opaque
# blind objects are looked up here when a protected evaluation needs them.
_OPEN_BLINDS: dict[str, object] = {}


class AdditiveAlphaBlind:
    """Opaque persistent additive blind for alpha_s.  No offset accessor.

    Same protection model as the shared Lambda PersistentBlind: owner-only
    binary seed file plus a public identity marker, refusal to recreate a
    missing seed, no pickling and no repr of the secret.  It protects against
    accidental disclosure, not against deliberately reading the seed.
    """

    __slots__ = ("__path", "__identity")

    def __init__(self, path) -> None:
        from ._analysis_engine.lambda_parameter.blinding import BlindingError
        resolved = Path(path).expanduser().absolute()
        identity = self._identity(self._read_seed(resolved))
        marker = resolved.with_name(resolved.name + ".identity")
        if not marker.is_file() or marker.read_text().strip() != identity:
            raise BlindingError("alpha_s blind identity is missing or changed; refusing to reblind")
        self.__path, self.__identity = resolved, identity

    @classmethod
    def open_or_create(cls, path) -> "AdditiveAlphaBlind":
        import secrets
        from ._analysis_engine.lambda_parameter.blinding import BlindingError
        destination = Path(path).expanduser().absolute()
        marker = destination.with_name(destination.name + ".identity")
        if destination.exists() or destination.is_symlink():
            return cls(destination)
        if marker.exists():
            raise BlindingError("alpha_s seed is missing for an existing blind; restore its private backup")
        destination.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        seed = secrets.token_bytes(64)
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_ALPHA_MAGIC + seed)
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(cls._identity(seed) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return cls(destination)

    @staticmethod
    def _identity(seed: bytes) -> str:
        import hashlib
        return "alpha-" + hashlib.sha256(b"betafn-alpha-s-public-id\0" + seed).hexdigest()[:24]

    @staticmethod
    def _read_seed(path: Path) -> bytes:
        import stat
        from ._analysis_engine.lambda_parameter.blinding import BlindingError
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) & 0o077):
                    raise BlindingError("alpha_s blind seed must be a regular owner-only file")
                payload = stream.read(len(_ALPHA_MAGIC) + 65)
        except OSError:
            raise BlindingError("cannot open private alpha_s blind; no numerical value released") from None
        if len(payload) != len(_ALPHA_MAGIC) + 64 or not payload.startswith(_ALPHA_MAGIC):
            raise BlindingError("invalid private alpha_s blind file")
        return payload[len(_ALPHA_MAGIC):]

    @property
    def identity(self) -> str:
        return self.__identity

    def __repr__(self) -> str:
        return f"AdditiveAlphaBlind(identity={self.identity!r}, offset=<protected>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("blinding secrets cannot be pickled; reopen the private alpha_s blind explicitly")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __offset(self) -> float:
        import hmac
        from ._analysis_engine.lambda_parameter.blinding import BlindingError
        seed = self._read_seed(self.__path)
        if self._identity(seed) != self.identity:
            raise BlindingError("alpha_s blind changed while the calculation was running")
        bits = int.from_bytes(hmac.digest(seed, b"betafn-alpha-s-offset-v1", "sha256")[:8], "big") >> 11
        low, high = ALPHA_OFFSET_RANGE
        return low + (high - low) * bits / 2**53

    def _evaluate_blinded(self, computation):
        """Return computation(offset).  Sanctioned caller: full_strong_coupling only.

        The computation must add the offset to every alpha_s value it returns
        and must not return the offset or any unblinded alpha_s.
        """
        if not callable(computation):
            raise TypeError("alpha_s blinding needs a computation")
        return computation(self.__offset())

    def _explicit_release(self, value, confirmation: str):
        """Remove the offset from ONE blinded alpha_s value (GVar or float)."""
        from ._analysis_engine.lambda_parameter.blinding import BlindingError
        if confirmation != ALPHA_RELEASE_PHRASE:
            raise BlindingError("unblinding alpha_s requires the exact explicit confirmation phrase")
        return value - self.__offset()


def _register(blind):
    _OPEN_BLINDS[blind.identity] = blind
    return blind


def registered_blind(identity: str):
    """Return an already-opened blind by PUBLIC identity (process-local)."""
    from ._analysis_engine.lambda_parameter.blinding import BlindingError
    try:
        return _OPEN_BLINDS[identity]
    except KeyError:
        raise BlindingError(f"Blind {identity!r} is not open in this process; reopen the private "
                            "pair with open_shared_lambda_blind/open_shared_alpha_blind") from None


def open_shared_alpha_blind(path=None, *, expected_identity=None) -> AdditiveAlphaBlind:
    """Open an EXISTING alpha_s blind; never create one and never fall back."""
    from ._analysis_engine.lambda_parameter.blinding import BlindingError
    configured = path if path is not None else (os.environ.get(SHARED_ALPHA_BLIND_FILE_ENV)
                                                or DEFAULT_SHARED_ALPHA_BLIND_FILE)
    destination = Path(configured).expanduser().absolute()
    if not destination.is_file() or not destination.with_name(destination.name + ".identity").is_file():
        raise BlindingError("Shared alpha_s blinding pair is missing; no replacement or inherited blind will be used")
    blind = AdditiveAlphaBlind(destination)
    if expected_identity is not None and blind.identity != expected_identity:
        raise BlindingError("alpha_s blind identity differs from the declared comparison identity")
    return _register(blind)


def initialize_shared_alpha_blind(directory=None):
    """Explicit one-time setup of the alpha_s blind and its private share bundle.

    Never called by fitting.  Repeated calls reopen the same seed.  Returns
    paths and the PUBLIC identity only.
    """
    import stat
    import zipfile
    from ._analysis_engine.lambda_parameter.blinding import BlindingError
    folder = (Path(directory).expanduser().absolute() if directory is not None
              else DEFAULT_SHARED_ALPHA_BLIND_FILE.parent)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.stat()
    if folder.is_symlink() or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise BlindingError("Production blind directory must be owner-only and not a symbolic link")
    seed = folder / DEFAULT_SHARED_ALPHA_BLIND_FILE.name
    archive = folder / "alpha-s-blind-share.zip"
    if archive.exists() and not seed.is_file():
        raise BlindingError("alpha_s seed is missing; restore the existing private bundle instead of generating a new blind")
    blind = AdditiveAlphaBlind.open_or_create(seed)
    marker = seed.with_name(seed.name + ".identity")
    readme = f"""Shared production alpha_s blind (additive), ContinuousBetaFunction

PUBLIC ALPHA_S BLIND ID: {blind.identity}

Lambda keeps its own shared multiplicative blind (lambda.blind).  alpha_s is
computed inside a protected route from the TRUE Lambda and then shifted by a
secret constant offset drawn uniformly from {ALPHA_OFFSET_RANGE}.  Absolute
uncertainties, covariances and error budgets of alpha_s are therefore exact;
fractional precision uses the blinded value in the denominator.

Seed format: {_ALPHA_MAGIC!r} followed by 64 random bytes; offset =
low + (high-low) * (HMAC-SHA256(seed, b'betafn-alpha-s-offset-v1')[:8] >> 11) / 2**53.
Store privately (directory 700, files 600); never print the seed or offset.
"""
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist()) != {seed.name, marker.name, "README.txt"}:
                raise BlindingError("Existing alpha_s share bundle has unexpected members")
            if bundle.read(marker.name).decode().strip() != blind.identity:
                raise BlindingError("Existing alpha_s share bundle has another blind identity")
    else:
        fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(seed, seed.name)
                bundle.write(marker, marker.name)
                entry = zipfile.ZipInfo("README.txt")
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | 0o600) << 16
                bundle.writestr(entry, readme)
    return dict(identity=blind.identity, seed_file=seed, identity_file=marker, share_bundle=archive)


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
