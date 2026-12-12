from .residencetime import *

from .._aliases import resolve as _resolve


#deprecated aliases of the general blocks -> module that defines them
_ALIASES = {
    "Process": "residencetime",
}

#blocks that moved to pathsim core and to pathsim-fusion, still accessible
#from here as deprecated aliases -> (module, package)
_MOVED = {
    "Splitter": ("pathsim.blocks", "pathsim"),
    "GLC": ("pathsim_fusion", "pathsim-fusion"),
    "Bubbler4": ("pathsim_fusion", "pathsim-fusion"),
    "IonisationChamber": ("pathsim_fusion", "pathsim-fusion"),
}


def __getattr__(name):
    """Deprecated aliases of the general blocks and of the blocks that moved,
    they are resolved on access and are not registered as blocks of this package.
    """
    import importlib
    import warnings

    if name not in _MOVED:
        return _resolve(__name__, _ALIASES, name)

    module, package = _MOVED[name]
    warnings.warn(
        f"'{name}' has moved to '{module}', import it from there",
        DeprecationWarning,
        stacklevel=2
        )

    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as e:
        raise ImportError(f"'{name}' has moved to {package}: pip install {package}") from e
