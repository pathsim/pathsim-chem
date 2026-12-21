#########################################################################################
##
##                                  Deprecated Aliases
##
##    Aliases of the general blocks that keep the names, signatures and ports of
##    the special cases they replace. The subpackages resolve them in their
##    module '__getattr__', so they are not registered as blocks of the package
##    and do not appear in block libraries such as PathView.
##
#########################################################################################

# IMPORTS ===============================================================================

import importlib


# FUNCTIONS =============================================================================

def resolve(package, aliases, name):
    """Return the alias 'name' from the module of 'package' that defines it.

    Parameters
    ----------
    package : str
        name of the subpackage
    aliases : dict[str, str]
        names of the aliases mapped to the modules of the subpackage that define them
    name : str
        name of the attribute

    Returns
    -------
    alias : type
        the alias class, it warns when it is instantiated
    """
    if name not in aliases:
        raise AttributeError(f"module '{package}' has no attribute '{name}'")
    return getattr(importlib.import_module(f"{package}.{aliases[name]}"), name)
