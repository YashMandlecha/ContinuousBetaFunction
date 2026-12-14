"""Load the repository-local numerical engine and ordinary dependencies.

Only qcdevol and the RunDec wrapper/compatible extension are reused from the
configured installation; NumPy/SciPy/gvar use the active kernel. No foreign
site-packages folder is appended to sys.path or installed automatically.
"""
from pathlib import Path
import importlib
import importlib.util
import sys
import tempfile

_DEPENDENCY_IMPORT_ROOTS = []


def load_qcdevol(package_directory=None):
    if importlib.util.find_spec("qcdevol") is not None:
        return importlib.import_module("qcdevol")
    if package_directory is None:
        raise ImportError("qcdevol is unavailable; set QCDEVOL_PACKAGE_DIR to its existing package directory")
    package = Path(package_directory).expanduser().resolve()
    if package.name != "qcdevol" or not (package / "__init__.py").is_file():
        raise ImportError("QCDEVOL_PACKAGE_DIR must point to an existing qcdevol package")
    # A spawn worker imports the toolkit afresh. Expose only this pure-Python
    # dependency, not the foreign environment's NumPy/SciPy extension modules.
    # This temporary import alias is not an installation or a package copy.
    isolated = tempfile.TemporaryDirectory(prefix='cbf_qcdevol_import_')
    (Path(isolated.name) / 'qcdevol').symlink_to(package, target_is_directory=True)
    sys.path.insert(0, isolated.name)
    _DEPENDENCY_IMPORT_ROOTS.append(isolated)
    spec = importlib.util.spec_from_file_location("qcdevol", package / "__init__.py",
                                                submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["qcdevol"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        for key in tuple(sys.modules):
            if key == "qcdevol" or key.startswith("qcdevol."):
                del sys.modules[key]
        raise
    return module


def load_toolkit(source_root=None, qcdevol_directory=None):
    """Compatibility name: load this repository's independent numerical engine.

    source_root is accepted for old notebooks but never read or imported.
    """
    load_qcdevol(qcdevol_directory)
    return importlib.import_module('betafn._analysis_engine')


load_analysis_engine = load_toolkit


def load_rundec(module_directory=None):
    """Reuse the installed SWIG module and its extension without mixing environments."""
    if importlib.util.find_spec('rundec') is not None:
        return importlib.import_module('rundec')
    if module_directory is None:
        raise ImportError('Set RUNDEC_MODULE_DIR to the existing directory containing rundec.py')
    directory=Path(module_directory).expanduser().resolve()
    from importlib.machinery import EXTENSION_SUFFIXES
    extension=next((directory/('_rundec'+s) for s in EXTENSION_SUFFIXES
                    if (directory/('_rundec'+s)).is_file()),None)
    if extension is None or not (directory/'rundec.py').is_file():
        raise ImportError('Missing rundec.py or a compatible _rundec extension')
    loaded=[]
    try:
        for name,path in (('_rundec',extension),('rundec',directory/'rundec.py')):
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module;loaded.append(name)
            spec.loader.exec_module(module)
        return sys.modules['rundec']
    except Exception:
        for name in loaded:sys.modules.pop(name,None)
        raise
