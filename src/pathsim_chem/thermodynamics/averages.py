#########################################################################################
##
##                    IK-CAPE Calculation of Averages (Chapter 3)
##
##    Mixing rules for computing mixture properties from pure component values
##    and composition data.
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from pathsim.blocks.function import Function
from pathsim.utils.deprecation import deprecated


__all__ = [
    "PowerMean",
    "LambdaAverage",
    "WilkeViscosity",
    "WassiljewaMasonSaxena",
    "DIPPRLiquidConductivity",
    ]


# HELPERS ===============================================================================

def _power_mean(w, v, p):
    """Weighted power mean of the values 'v' with the weights 'w' and the
    exponent 'p', the weighted geometric mean for 'p = 0'.
    """
    v = np.asarray(v, dtype=float)
    if p == 0:
        return np.exp(np.dot(w, np.log(v)))
    return np.dot(w, v**p)**(1 / p)


def _wilke_average(y, M, v, eta):
    """Wilke mixing rule of the values 'v' with the mole fractions 'y', the
    molecular weights 'M' and the interaction factors from the viscosities 'eta'.
    """
    F = ((1 + np.sqrt(eta[:, None] / eta) * (M / M[:, None])**0.25)**2
         / np.sqrt(8 * (1 + M[:, None] / M)))
    return np.sum(y * v / (F @ y))


# BLOCKS ================================================================================

class PowerMean(Function):
    r"""Weighted power mean of pure component values (IK-CAPE Chapter 3).

    .. math::

        \text{average} = \left( \sum_i w_i \, \text{value}_i^p \right)^{1/p}

    and the weighted geometric mean for :math:`p = 0`

    .. math::

        \ln(\text{average}) = \sum_i w_i \, \ln(\text{value}_i)

    The arithmetic, geometric and harmonic means are :math:`p = 1, 0, -1`. The
    weights are used as they are, weights such as mass fractions that do not sum
    up to one have to be normalised.

    Parameters
    ----------
    w : array_like
        weights of the components, for example mole fractions, one input per weight
    p : float
        exponent of the mean
    """

    output_port_labels = {"average": 0}

    def __init__(self, w, p=1.0):
        self.w = np.asarray(w, dtype=float)
        self.p = p
        super().__init__(func=self._eval)

    def _eval(self, *values):
        return _power_mean(self.w, values, self.p)


@deprecated(version="1.0.0", replacement="PowerMean")
class MolarAverage(PowerMean):
    r"""Molar average (IK-CAPE code: MOLA), :class:`PowerMean` with :math:`p = 1`.

    .. math::

        \text{average} = \sum_i x_i \, \text{value}_i

    Parameters
    ----------
    x : array_like
        mole fractions
    """

    def __init__(self, x):
        super().__init__(x, p=1)


@deprecated(version="1.0.0", replacement="PowerMean")
class MassAverage(PowerMean):
    r"""Mass fraction average (IK-CAPE code: MASS), :class:`PowerMean` with
    :math:`p = 1` and the normalised mass fractions.

    .. math::

        \text{average} = \frac{\sum_i w_i \, \text{value}_i}{\sum_i w_i}

    Parameters
    ----------
    w : array_like
        mass fractions
    """

    def __init__(self, w):
        w = np.asarray(w, dtype=float)
        super().__init__(w / np.sum(w), p=1)


@deprecated(version="1.0.0", replacement="PowerMean")
class LogMolarAverage(PowerMean):
    r"""Logarithmic molar average (IK-CAPE code: MOLG), :class:`PowerMean` with
    :math:`p = 0`.

    .. math::

        \ln(\text{average}) = \sum_i x_i \, \ln(\text{value}_i)

    Parameters
    ----------
    x : array_like
        mole fractions
    """

    def __init__(self, x):
        super().__init__(x, p=0)


@deprecated(version="1.0.0", replacement="PowerMean")
class LogMassAverage(PowerMean):
    r"""Logarithmic mass fraction average (IK-CAPE code: MALG), :class:`PowerMean`
    with :math:`p = 0` and the normalised mass fractions.

    .. math::

        \ln(\text{average}) = \frac{\sum_i w_i \, \ln(\text{value}_i)}{\sum_i w_i}

    Parameters
    ----------
    w : array_like
        mass fractions
    """

    def __init__(self, w):
        w = np.asarray(w, dtype=float)
        super().__init__(w / np.sum(w), p=0)


class LambdaAverage(Function):
    r"""Thermal conductivity average for gaseous mixtures (IK-CAPE code: LAMB),
    the mean of the arithmetic and the harmonic :class:`PowerMean`.

    .. math::

        \lambda_m = 0.5 \left( \sum_i x_i \, \lambda_i
        + \frac{1}{\sum_i x_i / \lambda_i} \right)

    Parameters
    ----------
    x : array_like
        Mole fractions for each component. Determines the number of input ports.
    """

    output_port_labels = {"average": 0}

    def __init__(self, x):
        self.x = np.asarray(x, dtype=float)
        super().__init__(func=self._eval)

    def _eval(self, *values):
        return 0.5 * (_power_mean(self.x, values, 1) + _power_mean(self.x, values, -1))


@deprecated(version="1.0.0", replacement="PowerMean")
class ViscosityAverage(PowerMean):
    r"""Viscosity average for gaseous mixtures (IK-CAPE code: VISC),
    :class:`PowerMean` with :math:`p = 1` and the normalised weights
    :math:`x_i \sqrt{M_i}`.

    .. math::

        \mu_m = \frac{\sum_i x_i \, \sqrt{M_i} \, \mu_i}
                     {\sum_i x_i \, \sqrt{M_i}}

    Parameters
    ----------
    x : array_like
        mole fractions
    M : array_like
        molecular weights [kg/kmol]
    """

    def __init__(self, x, M):
        w = np.asarray(x, dtype=float) * np.sqrt(np.asarray(M, dtype=float))
        super().__init__(w / np.sum(w), p=1)


@deprecated(version="1.0.0", replacement="PowerMean")
class VolumeAverage(PowerMean):
    r"""Volume based density average (IK-CAPE code: VOLU), :class:`PowerMean`
    with :math:`p = -1`.

    .. math::

        \rho_m = \frac{1}{\sum_i x_i / \rho_i}

    Parameters
    ----------
    x : array_like
        mole fractions
    """

    def __init__(self, x):
        super().__init__(x, p=-1)


class WilkeViscosity(Function):
    r"""Wilke mixing rule for gas viscosity (IK-CAPE code: WILK).

    .. math::

        \mu_m = \sum_i \frac{y_i \, \mu_i}{\sum_j y_j \, F_{ij}}

    .. math::

        F_{ij} = \frac{\left(1 + \sqrt{\mu_i / \mu_j}
        \, \sqrt[4]{M_j / M_i}\right)^2}
        {\sqrt{8 \left(1 + M_i / M_j\right)}}

    Parameters
    ----------
    y : array_like
        Mole fractions (vapor phase) for each component.
    M : array_like
        Molecular weights [kg/kmol] for each component.
    """

    output_port_labels = {"average": 0}

    def __init__(self, y, M):
        self.y = np.asarray(y, dtype=float)
        self.M = np.asarray(M, dtype=float)
        super().__init__(func=self._eval)

    def _eval(self, *values):
        mu = np.asarray(values, dtype=float)
        return _wilke_average(self.y, self.M, mu, mu)


class WassiljewaMasonSaxena(Function):
    r"""Wassiljewa-Mason-Saxena mixing rule for gas thermal conductivity
    (IK-CAPE code: WAMA).

    .. math::

        \lambda_m = \sum_i \frac{y_i \, \lambda_i}{\sum_j y_j \, F_{ij}}

    where :math:`F_{ij}` uses viscosity values :math:`\eta`:

    .. math::

        F_{ij} = \frac{\left(1 + \sqrt{\eta_i / \eta_j}
        \, \sqrt[4]{M_j / M_i}\right)^2}
        {\sqrt{8 \left(1 + M_i / M_j\right)}}

    The first N inputs are thermal conductivities, the next N are viscosities.

    Parameters
    ----------
    y : array_like
        Mole fractions (vapor phase) for each component.
    M : array_like
        Molecular weights [kg/kmol] for each component.
    """

    output_port_labels = {"average": 0}

    def __init__(self, y, M):
        self.y = np.asarray(y, dtype=float)
        self.M = np.asarray(M, dtype=float)
        self.n = len(self.M)
        super().__init__(func=self._eval)

    def _eval(self, *inputs):
        lam = np.asarray(inputs[:self.n], dtype=float)
        eta = np.asarray(inputs[self.n:], dtype=float)
        return _wilke_average(self.y, self.M, lam, eta)


@deprecated(version="1.0.0", replacement="PowerMean")
class DIPPRSurfaceTension(PowerMean):
    r"""DIPPR surface tension average (IK-CAPE code: DIST), :class:`PowerMean`
    with :math:`p = 1/4` and the normalised weights :math:`x_i V_i`.

    .. math::

        \text{average} = \left(
        \frac{\sum_i x_i \, V_i \, \text{value}_i^{1/4}}
        {\sum_i x_i \, V_i} \right)^4

    Parameters
    ----------
    x : array_like
        mole fractions
    V : array_like
        molar volumes [m^3/kmol]
    """

    def __init__(self, x, V):
        w = np.asarray(x, dtype=float) * np.asarray(V, dtype=float)
        super().__init__(w / np.sum(w), p=0.25)


class DIPPRLiquidConductivity(Function):
    r"""DIPPR liquid thermal conductivity average (IK-CAPE code: DIKL).

    .. math::

        \text{average} = \sum_i \sum_j \frac{2 \, xv_i \, xv_j}
        {1/\text{value}_i + 1/\text{value}_j}

    where :math:`xv_i = x_i V_i / \sum_j x_j V_j` are the volume fractions.

    Parameters
    ----------
    x : array_like
        Mole fractions for each component.
    V : array_like
        Molar volumes [m^3/kmol] for each component.
    """

    output_port_labels = {"average": 0}

    def __init__(self, x, V):
        self.x = np.asarray(x, dtype=float)
        self.V = np.asarray(V, dtype=float)
        xV = self.x * self.V
        self.xv = xV / np.sum(xV)
        super().__init__(func=self._eval)

    def _eval(self, *values):
        v = np.asarray(values)
        n = len(v)
        result = 0.0
        for i in range(n):
            for j in range(n):
                result += 2 * self.xv[i] * self.xv[j] / (1 / v[i] + 1 / v[j])
        return result
