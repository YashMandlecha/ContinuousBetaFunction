"""Persistent multiplicative blinding; secrets never enter scientific results.

This protects against accidental disclosure in notebooks, repr, serialization,
reports, and ordinary API use. It is not a security boundary against someone
who deliberately reads process memory or the private seed file. A fixed random
seed determines one uniform factor in [0.5,1.5), shared by every scheme/result.
Only the separate, explicitly confirmed unblinding module removes the blind.

Sources. Multiplicative blinding of a final normalization: Klein and Roodman, Annu. Rev.
Nucl. Part. Sci. 55 (2005) 141–163, https://doi.org/10.1146/annurev.nucl.55.090704.151521. The declared factor range and the seed handling are
toolkit choices.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import hmac
import math
import os
import secrets
import stat
from collections.abc import Callable
from typing import Any
import gvar as gv

_MAGIC = b'GFRG-LAMBDA-BLIND\x01'
# The declared, public range of the blinding factor (see the module docstring
# and _log_factor). Blind-safe displays take the window from here, never from
# a blind object.
DECLARED_FACTOR_RANGE: tuple[float, float] = (0.5, 1.5)


class BlindingError(ValueError):
    """Missing, changed, or improperly accessed blinding state."""


@dataclass(frozen=True)
class BlindedValue:
    """The numeric value is ALREADY blinded; no unblinded original is retained."""
    value: Any
    scheme: str
    blind_id: str
    normalization: str = 'sqrt(8t0)'

    def __repr__(self) -> str:
        return (f'BlindedValue({self.value!s}, normalization={self.normalization!r}, '
                f'scheme={self.scheme!r}, blind_id={self.blind_id!r})')

    def converted(self, factor: float, scheme: str) -> BlindedValue:
        if not math.isfinite(factor) or factor <= 0:
            raise BlindingError('scheme conversion must be finite and positive')
        return BlindedValue(self.value * factor, scheme, self.blind_id, self.normalization)


class PersistentBlind:
    """Opaque persistent blind with no public factor/seed accessor.

    The seed is an owner-only binary file, never a plaintext blinding factor.
    A public identity marker prevents silent recreation if the seed disappears.
    Use the SAME path on every run; keep the secret file in private backups.
    """
    __slots__ = ('__path', '__identity')

    def __init__(self, path: str | Path) -> None:
        resolved = Path(path).expanduser().absolute()
        identity = self._identity(self._read_seed(resolved))
        marker = resolved.with_name(resolved.name + '.identity')
        if not marker.is_file() or marker.read_text().strip() != identity:
            raise BlindingError('blind identity is missing or changed; refusing to reblind')
        self.__path, self.__identity = resolved, identity

    @classmethod
    def open_or_create(cls, path: str | Path) -> PersistentBlind:
        destination = Path(path).expanduser().absolute()
        marker = destination.with_name(destination.name + '.identity')
        if destination.exists() or destination.is_symlink():
            return cls(destination)
        if marker.exists():
            raise BlindingError('secret seed is missing for an existing blind; restore its private backup')
        destination.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        seed = secrets.token_bytes(64)
        try:
            descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            return cls(destination)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(_MAGIC + seed)
            stream.flush()
            os.fsync(stream.fileno())
        # A concurrent creation leaves a short incomplete interval; opening it
        # fails safely instead of inventing a second seed or returning a factor.
        descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(cls._identity(seed) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return cls(destination)

    @staticmethod
    def _identity(seed: bytes) -> str:
        return hashlib.sha256(b'gfrg-lambda-public-id\0' + seed).hexdigest()[:24]

    @staticmethod
    def _read_seed(path: Path) -> bytes:
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(descriptor, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) & 0o077):
                    raise BlindingError('blind seed must be a regular owner-only file')
                payload = stream.read(len(_MAGIC) + 65)
            if len(payload) != len(_MAGIC) + 64 or not payload.startswith(_MAGIC):
                raise BlindingError('invalid private blind file')
            return payload[len(_MAGIC):]
        except OSError:
            raise BlindingError('cannot open private blind; no numerical value released') from None

    @property
    def identity(self) -> str:
        return self.__identity

    def __repr__(self) -> str:
        return f'PersistentBlind(identity={self.identity!r}, factor=<protected>)'

    def __reduce_ex__(self, protocol: int) -> Any:
        raise TypeError('blinding secrets cannot be pickled; reopen the private blind explicitly')

    def __copy__(self) -> PersistentBlind:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> PersistentBlind:
        return self

    def __log_factor(self) -> float:
        seed = self._read_seed(self.__path)
        if self._identity(seed) != self.identity:
            raise BlindingError('blind changed while the calculation was running')
        bits = int.from_bytes(hmac.digest(seed, b'gfrg-lambda-factor-v1', 'sha256')[:8], 'big') >> 11
        return math.log(0.5 + bits / 2**53)

    def _apply_log(self, logarithm: Any, *, scheme: str = 'GF') -> BlindedValue:
        """Exponentiate only AFTER adding the blind; raw normalization is not retained."""
        try:
            value = gv.exp(logarithm + self.__log_factor())
            if not math.isfinite(float(gv.mean(value))) or not math.isfinite(float(gv.sdev(value))):
                raise BlindingError('non-finite blinded normalization')
            return BlindedValue(value, scheme, self.identity)
        except (OverflowError, FloatingPointError):
            raise BlindingError('normalization arithmetic failed; no numerical value released') from None

    def _evaluate_at_blinded_scale(self, computation: Callable[[float], Any]) -> tuple[Any, str]:
        """Energy-scale blind: return (computation(shift), identity), shift = ln(mu_b^2/mu^2) = -2 ln f.

        The nominal scale mu is replaced by mu_b = mu/f everywhere it enters, so a blinded
        coupling obeys alpha_b(mu) = alpha(mu/f), the same as Lambda_b = f*Lambda. Sanctioned
        caller: ``strong_coupling.sftx.ShortFlowTimeExpansion.run`` only (ADR 0006, user decision
        2026-12-04). ``computation`` must return tau->0 limits only; every intermediate depending
        on the shift (finite-flow-time couplings, blinded logarithms, fit residuals) stays inside it.
        """
        if not callable(computation):
            raise BlindingError('energy-scale blinding needs a computation')
        try:
            return computation(-2.0 * self.__log_factor()), self.identity
        except (OverflowError, FloatingPointError, ZeroDivisionError):
            raise BlindingError('blinded-scale arithmetic failed; no numerical value released') from None

    def _explicit_release(self, value: BlindedValue, confirmation: str) -> Any:
        if (not isinstance(value, BlindedValue)
                or confirmation != f'I explicitly choose to unblind {value.normalization} * Lambda.'):
            raise BlindingError('unblinding requires the exact explicit confirmation phrase')
        if value.blind_id != self.identity:
            raise BlindingError('result and private blind have different identities')
        return value.value * math.exp(-self.__log_factor())
