#########################################################################################
##
##                    IK-CAPE Fugacity Coefficients (Chapter 8)
##
##    Fugacity coefficients from cubic equations of state and the
##    virial equation for vapor-liquid equilibrium calculations.
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from pathsim.blocks.function import Function

from ..constants import R

from .equations_of_state import _solve_cubic_eos, _CubicParameters


# BLOCKS ================================================================================

class FugacityRKS(Function):
    r"""Fugacity coefficients from the Soave-Redlich-Kwong EoS (IK-CAPE Chapter 8.1).

    Computes the fugacity coefficient of each component in a vapor or liquid
    phase using the Soave-Redlich-Kwong cubic equation of state. The fugacity
    coefficient :math:`\phi_i` relates the fugacity of a real gas to its
    partial pressure and is essential for rigorous VLE calculations:

    .. math::

        f_i = \phi_i \, y_i \, P

    For a pure component the fugacity coefficient is:

    .. math::

        \ln \phi_i = Z_i - 1 - \ln(Z_i - B_i)
        - \frac{A_i}{B_i} \ln\!\left(1 + \frac{B_i}{Z_i}\right)

    For component *i* in a mixture:

    .. math::

        \ln \phi_i = \frac{b_i}{b_m}(Z_m - 1) - \ln(Z_m - B_m)
        + \frac{A_m}{B_m}\left(\frac{b_i}{b_m}
        - \frac{2\sum_j x_j a_{ij}}{a_m}\right)
        \ln\!\left(1 + \frac{B_m}{Z_m}\right)

    **Input ports:** ``T`` -- temperature [K], ``P`` -- pressure [Pa].

    **Output ports:** ``phi_0``, ``phi_1``, ... -- fugacity coefficient [-]
    for each component (one output per component).

    Parameters
    ----------
    Tc : float or array_like
        Critical temperature(s) [K].
    Pc : float or array_like
        Critical pressure(s) [Pa].
    omega : float or array_like
        Acentric factor(s) [-].
    x : array_like, optional
        Mole fractions [N]. Required for mixtures, omit for pure components.
    k : array_like, optional
        Binary interaction parameters [N x N]. Default: zero for all pairs.
    phase : str, optional
        ``"vapor"`` (default) or ``"liquid"`` -- selects the EoS root.
    """

    input_port_labels = {"T": 0, "P": 1}

    def __init__(self, Tc, Pc, omega, x=None, k=None, phase="vapor"):
        self.params = _CubicParameters("SRK", Tc, Pc, omega, x, k)
        self.phase = phase
        super().__init__(func=self._eval)

    def _eval(self, T, P):
        a_m, b_m, _, a_ij = self.params(T)

        # dimensionless parameters
        A_m = a_m * P / (R**2 * T**2)
        B_m = b_m * P / (R * T)

        # solve cubic: Z^3 - Z^2 + (A-B-B^2)*Z - AB = 0
        coeffs = [1, -1, A_m - B_m - B_m**2, -A_m * B_m]
        Z = _solve_cubic_eos(coeffs, self.phase)

        # fugacity coefficients for each component
        b_r = self.params.b / b_m
        sum_xa = a_ij @ self.params.x
        ln_phi = (b_r * (Z - 1)
                  - np.log(Z - B_m)
                  + A_m / B_m * (b_r - 2.0 * sum_xa / a_m)
                  * np.log(1 + B_m / Z))

        return tuple(np.exp(ln_phi))


class FugacityPR(Function):
    r"""Fugacity coefficients from the Peng-Robinson EoS (IK-CAPE Chapter 8.2).

    Computes the fugacity coefficient of each component in a vapor or liquid
    phase using the Peng-Robinson cubic equation of state. The PR EoS
    provides improved liquid density predictions compared to SRK and is
    widely used for hydrocarbon and industrial fluid systems.

    For a pure component:

    .. math::

        \ln \phi_i = Z_i - 1 - \ln(Z_i - B_i)
        - \frac{A_i}{2\sqrt{2}\,B_i}
        \ln\frac{Z_i + (1+\sqrt{2})B_i}{Z_i + (1-\sqrt{2})B_i}

    For component *i* in a mixture:

    .. math::

        \ln \phi_i = \frac{b_i}{b_m}(Z_m - 1) - \ln(Z_m - B_m)
        - \frac{A_m}{2\sqrt{2}\,B_m}
        \left(\frac{2\sum_j x_j a_{ij}}{a_m} - \frac{b_i}{b_m}\right)
        \ln\frac{Z_m + (1+\sqrt{2})B_m}{Z_m + (1-\sqrt{2})B_m}

    **Input ports:** ``T`` -- temperature [K], ``P`` -- pressure [Pa].

    **Output ports:** ``phi_0``, ``phi_1``, ... -- fugacity coefficient [-]
    for each component.

    Parameters
    ----------
    Tc : float or array_like
        Critical temperature(s) [K].
    Pc : float or array_like
        Critical pressure(s) [Pa].
    omega : float or array_like
        Acentric factor(s) [-].
    x : array_like, optional
        Mole fractions [N]. Required for mixtures, omit for pure components.
    k : array_like, optional
        Binary interaction parameters [N x N]. Default: zero for all pairs.
    phase : str, optional
        ``"vapor"`` (default) or ``"liquid"`` -- selects the EoS root.
    """

    input_port_labels = {"T": 0, "P": 1}

    def __init__(self, Tc, Pc, omega, x=None, k=None, phase="vapor"):
        self.params = _CubicParameters("PR", Tc, Pc, omega, x, k)
        self.phase = phase
        super().__init__(func=self._eval)

    def _eval(self, T, P):
        a_m, b_m, _, a_ij = self.params(T)
        sqrt2 = np.sqrt(2.0)

        # dimensionless parameters
        A_m = a_m * P / (R**2 * T**2)
        B_m = b_m * P / (R * T)

        # solve PR cubic: Z^3 - (1-B)Z^2 + (A-3B^2-2B)Z - (AB-B^2-B^3) = 0
        coeffs = [1,
                  -(1 - B_m),
                  A_m - 3 * B_m**2 - 2 * B_m,
                  -(A_m * B_m - B_m**2 - B_m**3)]
        Z = _solve_cubic_eos(coeffs, self.phase)

        # fugacity coefficients for each component
        log_term = np.log((Z + (1 + sqrt2) * B_m) / (Z + (1 - sqrt2) * B_m))
        b_r = self.params.b / b_m
        sum_xa = a_ij @ self.params.x
        ln_phi = (b_r * (Z - 1)
                  - np.log(Z - B_m)
                  - A_m / (2 * sqrt2 * B_m)
                  * (2.0 * sum_xa / a_m - b_r)
                  * log_term)

        return tuple(np.exp(ln_phi))


class FugacityVirial(Function):
    r"""Fugacity coefficients from the truncated virial equation (IK-CAPE Chapter 8.3).

    Computes fugacity coefficients using the second virial equation of state,
    which is valid at low to moderate pressures (typically below 10-15 bar).
    The virial EoS is theoretically exact in the limit of low density and is
    particularly useful for gases at moderate conditions where cubic EoS may
    be unnecessarily complex.

    For a pure component:

    .. math::

        \phi_i^0 = \frac{\exp(2 B_{ii} / v)}{1 + B_{ii}/v}

    where :math:`v` is the molar volume from:

    .. math::

        v = \frac{RT}{2P}\left(1 + \sqrt{1 + \frac{4 P B_{ii}}{RT}}\right)

    For component *i* in a mixture:

    .. math::

        \phi_i^v = \frac{\exp\!\left(\frac{2}{v}\sum_j y_j B_{ij}\right)}
        {1 + B_m/v}

    where :math:`B_m = \sum_i \sum_j y_i y_j B_{ij}` and
    :math:`Z_m = 1 + B_m/v`.

    **Input ports:** ``T`` -- temperature [K], ``P`` -- pressure [Pa].

    **Output ports:** ``phi_0``, ``phi_1``, ... -- fugacity coefficient [-]
    for each component.

    Parameters
    ----------
    B : array_like
        Second virial coefficients [N x N] in [m^3/mol]. For a pure component,
        pass a scalar or 1x1 array. For a mixture, pass the full symmetric
        matrix including cross-coefficients :math:`B_{ij}`.
        These are typically functions of temperature, but here assumed constant
        at the evaluation temperature.
    y : array_like, optional
        Vapor-phase mole fractions [N]. Required for mixtures.
    """

    input_port_labels = {"T": 0, "P": 1}

    def __init__(self, B, y=None):
        self.B = np.atleast_2d(np.asarray(B, dtype=float))
        self.nc = self.B.shape[0]

        if y is None:
            self.y = np.ones(1) if self.nc == 1 else None
        else:
            self.y = np.asarray(y, dtype=float)

        super().__init__(func=self._eval)

    def _eval(self, T, P):
        nc = self.nc
        y = self.y
        B_mat = self.B

        # mixture second virial coefficient
        B_m = 0.0
        for i in range(nc):
            for j in range(nc):
                B_m += y[i] * y[j] * B_mat[i, j]

        # molar volume from truncated virial
        v = R * T / (2 * P) * (1 + np.sqrt(1 + 4 * P * B_m / (R * T)))

        # fugacity coefficients
        ln_phi = np.zeros(nc)
        for i in range(nc):
            sum_yB = np.dot(y, B_mat[i, :])
            ln_phi[i] = 2.0 * sum_yB / v - np.log(1 + B_m / v)

        return tuple(np.exp(ln_phi))
