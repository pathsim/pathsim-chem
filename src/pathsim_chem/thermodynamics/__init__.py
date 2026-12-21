from .correlations import *
from .averages import *
from .activity_coefficients import *
from .equations_of_state import *
from .corrections import *
from .fugacity_coefficients import *
from .enthalpy import *
from .reactions import *

from .._aliases import resolve as _resolve


#deprecated aliases of the general blocks -> module that defines them
_ALIASES = {
    "Antoine": "correlations",
    "Kirchhoff": "correlations",
    "ExtendedKirchhoff": "correlations",
    "Sutherland": "correlations",
    "MolarAverage": "averages",
    "MassAverage": "averages",
    "LogMolarAverage": "averages",
    "LogMassAverage": "averages",
    "ViscosityAverage": "averages",
    "VolumeAverage": "averages",
    "DIPPRSurfaceTension": "averages",
    "HenryConstant": "corrections",
    "KineticRateConstant": "reactions",
}


def __getattr__(name):
    """Deprecated aliases of the general blocks, they are resolved on access
    and are not registered as blocks of this package.
    """
    return _resolve(__name__, _ALIASES, name)
