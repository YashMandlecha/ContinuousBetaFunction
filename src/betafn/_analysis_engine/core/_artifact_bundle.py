"""Immutable member snapshots for directory checkpoints with a JSON commit record."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import tempfile

from .artifact_metadata import json_sha256


def _generation(directory, record_name, record):
    if 'artifact_metadata' in record:
        manifest = record['artifact_metadata']
        digest = manifest.get('artifact_id') if isinstance(manifest, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('invalid bundle artifact identifier')
    else:
        digest = 'legacy-' + json_sha256(record)
    return directory/'.artifact-members'/record_name/digest


def member_directory(directory, record_name, record):
    """Prefer immutable members, with a verified visible-file fallback on transfers."""
    generation = _generation(directory, record_name, record)
    return generation if generation.is_dir() else directory


@contextmanager
def open_member(directory, record_name, record, name):
    location = member_directory(directory, record_name, record)
    if location != directory:
        with (location/name).open('rb') as stream:
            yield stream
        return

    # A writer installs the previous generation before replacing any visible
    # member. Recheck after pinning the visible file to cover legacy refreshes.
    try:
        stream = (directory/name).open('rb')
    except OSError:
        location = member_directory(directory, record_name, record)
        if location == directory:
            raise
        stream = (location/name).open('rb')
    with stream:
        location = member_directory(directory, record_name, record)
        if location == directory:
            yield stream
        else:
            with (location/name).open('rb') as immutable:
                yield immutable


@contextmanager
def _publish_lock(directory):
    # Writers coordinate alias replacement and the final record rename.
    # Closing the descriptor releases the OS lock, including after a crash.
    with (directory/'.artifact-publish.lock').open('a+b') as lock:
        try:
            import fcntl
        except ImportError:
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _store_members(source, destination, names):
    if destination.is_dir():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory)/'members'
        staging.mkdir()
        for name in names:
            shutil.copy(source/name, staging/name)
        staging.replace(destination)


def _preserve_previous(directory, record_name, list_members):
    try:
        previous = json.loads((directory/record_name).read_text(encoding='utf-8'))
        if not isinstance(previous, dict):
            return
        names = list_members(previous)
        generation = _generation(directory, record_name, previous)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        # There is no usable previous record to preserve.
        return None
    if generation.is_dir():
        return generation
    if all((directory/name).is_file() for name in names):
        _store_members(directory, generation, (*names, record_name))
        return generation
    return None


def publish_bundle(staged, directory, record_name, record, names, list_members):
    """Atomically switch the record after publishing both generations and aliases."""
    with _publish_lock(directory):
        previous = _preserve_previous(directory, record_name, list_members)
        _store_members(staged, _generation(directory, record_name, record), (*names, record_name))
        replaced = []
        try:
            for name in names:
                (staged/name).replace(directory/name)
                replaced.append(name)
            (staged/record_name).replace(directory/record_name)
        except OSError:
            # The old record and its immutable generation are still usable.
            # Restore previously published conveniences when the I/O error permits.
            if previous is not None:
                for name in replaced:
                    if (previous/name).is_file():
                        try:
                            shutil.copy(previous/name, staged/name)
                            (staged/name).replace(directory/name)
                        except OSError:
                            pass
            raise
