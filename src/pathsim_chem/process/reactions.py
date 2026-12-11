#########################################################################################
##
##                       Reaction Network with Mass-Action Kinetics
##
#########################################################################################

# IMPORTS ===============================================================================

import re

import numpy as np

from pathsim.blocks.dynsys import DynamicalSystem

__all__ = ["Reactions"]


# CONSTANTS =============================================================================

#arrow between the reactants and the products
ARROW = "->"

#one term of a reaction side, an optional coefficient and a species name
TERM = re.compile(r"^\s*(\d*\.?\d+(?:[eE][-+]?\d+)?)?\s*([A-Za-z_]\w*)\s*$")


# HELPERS ===============================================================================

def _parse_side(side, equation):
    """Parse one side of a reaction equation into a dict of species and
    stoichiometric coefficients. An empty side has no species.
    """
    coefficients = {}
    if not side.strip():
        return coefficients
    for term in side.split("+"):
        match = TERM.match(term)
        if match is None:
            raise ValueError(f"cannot parse '{term.strip()}' in reaction '{equation}'")
        coefficient, species = match.groups()
        coefficient = 1.0 if coefficient is None else float(coefficient)
        if coefficient <= 0:
            raise ValueError(f"coefficient of '{species}' in reaction '{equation}' must be positive")
        coefficients[species] = coefficients.get(species, 0.0) + coefficient
    return coefficients


def _parse_reaction(equation):
    """Parse a reaction equation into dicts of the reactants and the products
    with their stoichiometric coefficients.
    """
    if equation.count(ARROW) != 1:
        raise ValueError(f"reaction '{equation}' needs exactly one '{ARROW}'")
    left, right = equation.split(ARROW)
    return _parse_side(left, equation), _parse_side(right, equation)


# BLOCKS ================================================================================

class Reactions(DynamicalSystem):
    """Chemical reaction network with mass-action kinetics.

    The block assembles the rate equations of the species concentrations from
    reaction equations and their rate constants, and integrates them as a
    dynamical system.

    Reaction equations
    ------------------
    A reaction equation is a string with the reactants on the left and the
    products on the right of the arrow ``->``, for example ``"A + 2 B -> C"``.

    Each side is a list of terms separated by ``+``. A term is a species name
    with an optional stoichiometric coefficient before it, such as ``2 B`` or
    ``2B``. The coefficient is a positive number, such as ``2``, ``0.5`` or
    ``1e-3``, and defaults to one. A species name starts with a letter or an
    underscore, followed by letters, digits and underscores, such as ``A``,
    ``H2O`` or ``CO2``. Spaces around the terms are optional. A species that
    appears twice on one side counts with the sum of its coefficients, so
    ``"A + A -> B"`` is the same reaction as ``"2 A -> B"``. A species can
    appear on both sides, as in the autocatalytic reaction ``"X -> 2 X"``.

    A side can be empty. ``"-> A"`` is an internal source of A with the
    constant rate :math:`k`, and ``"A ->"`` is an internal decay of A with
    the rate :math:`k [A]`.

    Every reaction has one direction. A reversible reaction is written as two
    reactions, the forward and the backward reaction, each with its own rate
    constant, for example ``{"A + B -> C": k_f, "C -> A + B": k_r}``.

    Rate equations
    --------------
    The reactions are elementary, so the reaction orders are the
    stoichiometric coefficients of the reactants. With the concentrations
    :math:`c_i` and the coefficients :math:`\\nu_{ij}` of species :math:`i`
    among the reactants and :math:`\\nu'_{ij}` among the products of reaction
    :math:`j`, the rate of reaction :math:`j` is the law of mass action

    .. math::

        r_j = k_j \\prod_i c_i^{\\nu_{ij}}

    Every reaction changes a species by its net coefficient times the rate.
    The changes of all reactions and the external source rate :math:`s_i`
    from the input of the species add up:

    .. math::

        \\frac{d c_i}{d t} = \\sum_j (\\nu'_{ij} - \\nu_{ij}) \\, r_j + s_i

    For example, ``{"A + B -> C": k1, "C -> A + B": k2, "2 C -> D": k3}``
    gives the rate equations

    .. math::

        \\begin{align}
            \\frac{d [A]}{d t} &= -k_1 [A] [B] + k_2 [C] + s_A \\\\
            \\frac{d [B]}{d t} &= -k_1 [A] [B] + k_2 [C] + s_B \\\\
            \\frac{d [C]}{d t} &= k_1 [A] [B] - k_2 [C] - 2 k_3 [C]^2 + s_C \\\\
            \\frac{d [D]}{d t} &= k_3 [C]^2 + s_D
        \\end{align}

    The block assembles the jacobian of the rate equations with respect to
    the concentrations analytically, for the implicit solvers.

    Inputs and outputs
    ------------------
    Every species has an input port with its external source rate
    :math:`s_i`, which is zero if the port is not connected, and an output
    port with its concentration. Both ports carry the name of the species.
    The ports are ordered by the first appearance of the species in the
    reactions, from the first to the last reaction and from left to right
    within a reaction.

    All quantities are in SI units. Concentrations are in mol/m^3, source
    rates are in mol/(m^3 s), and the rate constant of a reaction with the
    total reactant order :math:`n` is in (m^3/mol)^(n-1)/s.

    Example
    -------
    The Brusselator with all rate constants equal to one and the constant
    concentrations [A] = 1 and [B] = 3, which are part of the rate constants
    of the reactions with A and B. The products D and E do not react, so
    they are left out:

    .. code-block:: python

        Reactions(
            reactions={
                "-> X": 1.0,            # A -> X with k_1 [A]
                "2 X + Y -> 3 X": 1.0,
                "X -> Y": 3.0,          # B + X -> Y + D with k_3 [B]
                "X ->": 1.0,            # X -> E
            },
            initial_value={"X": 1.0, "Y": 1.0},
        )

    Parameters
    ----------
    reactions : dict[str, float]
        Reaction equations and their rate constants.
    initial_value : dict[str, float]
        Initial concentrations of the species [mol/m^3]. Species that are not
        listed start at zero.

    Attributes
    ----------
    species : list[str]
        Species in the order of the ports and the states.
    """

    def __init__(self, reactions, initial_value=None):

        if not reactions:
            raise ValueError("'reactions' is empty")

        parsed = [_parse_reaction(equation) for equation in reactions]

        #species in the order of their first appearance
        self.species = list(dict.fromkeys(
            name for reactants, products in parsed for name in (*reactants, *products)
            ))

        initial_value = initial_value or {}
        for name in initial_value:
            if name not in self.species:
                raise ValueError(f"'initial_value' has '{name}', which is in no reaction")

        #every species has a source rate input and a concentration output
        self.input_port_labels = {name: i for i, name in enumerate(self.species)}
        self.output_port_labels = dict(self.input_port_labels)

        #reaction orders and product coefficients, reactions x species
        index = self.input_port_labels
        orders = np.zeros((len(parsed), len(self.species)))
        products = np.zeros_like(orders)
        for j, (reac, prod) in enumerate(parsed):
            for name, nu in reac.items():
                orders[j, index[name]] = nu
            for name, nu in prod.items():
                products[j, index[name]] = nu

        #net stoichiometry, species x reactions
        net = (products - orders).T

        k = np.array([float(k) for k in reactions.values()])

        def _fn_d(x, u, t):
            rates = k * np.prod(x**orders, axis=1)
            return net @ rates + u

        def _jc_d(x, u, t):
            powers = x**orders
            drates = np.empty_like(orders)
            for i, nu in enumerate(orders.T):
                factors = powers.copy()
                factors[:, i] = nu * np.power(x[i], nu - 1, where=nu > 0, out=np.zeros_like(nu))
                drates[:, i] = k * np.prod(factors, axis=1)
            return net @ drates

        super().__init__(
            func_dyn=_fn_d,
            jac_dyn=_jc_d,
            func_alg=lambda x, u, t: x.copy(),
            initial_value=np.array([float(initial_value.get(name, 0.0)) for name in self.species]),
        )
