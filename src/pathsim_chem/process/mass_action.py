#########################################################################################
##
##                       Reaction Network with Mass-Action Kinetics
##
#########################################################################################

# IMPORTS ===============================================================================

import re

import numpy as np

from pathsim.blocks.dynsys import DynamicalSystem

__all__ = ["MassActionKinetics"]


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

class MassActionKinetics(DynamicalSystem):
    """Chemical reaction network with mass-action kinetics.

    Each reaction is a string that maps to its rate constant, so the reaction

    .. math::

        A + 2 B \\xrightarrow{k} C

    is ``{"A + 2 B -> C": k}``. Each species has an optional positive
    coefficient before it, which defaults to one, and its name starts with a
    letter or an underscore, such as ``H2O``. An empty side gives an internal
    source ``"-> A"`` with the rate `k` or an internal decay ``"A ->"`` with
    the rate `k [A]`. A reversible reaction is written as its forward and its
    backward reaction.

    The reactions are elementary, so the reaction orders are the coefficients
    of the reactants. The block assembles the rate equations

    .. math::

        \\frac{d c_i}{d t} = \\sum_j (\\nu'_{ij} - \\nu_{ij}) \\, k_j \\prod_l c_l^{\\nu_{lj}} + s_i

    and their jacobian, where `c` are the concentrations of the species, `k`
    the rate constants, `nu` and `nu'` the stoichiometric coefficients of the
    reactants and the products, and `s` the external source rates.

    Every species has an input with its source rate `s` and an output with its
    concentration. Both are named after the species and ordered by its first
    appearance in the reactions. Concentrations are in mol/m^3, source rates
    in mol/(m^3 s), and the rate constant of a reaction of total order `n` is
    in (m^3/mol)^(n-1)/s.

    Example
    -------
    The Brusselator consists of the reactions

    .. math::

        \\begin{align}
            A &\\xrightarrow{k_1} X \\\\
            2 X + Y &\\xrightarrow{k_2} 3 X \\\\
            B + X &\\xrightarrow{k_3} Y + D \\\\
            X &\\xrightarrow{k_4} E
        \\end{align}

    with constant concentrations [A] and [B]. They become part of the rate
    constants, and the products D and E are left out because they do not
    react. With all rate constants equal to one, [A] = 1 and [B] = 3:

    .. code-block:: python

        R = MassActionKinetics(
            reactions={
                "-> X": 1.0,            # k_1 [A]
                "2 X + Y -> 3 X": 1.0,
                "X -> Y": 3.0,          # k_3 [B]
                "X ->": 1.0,
            },
            initial_value={"X": 1.0, "Y": 1.0},
        )

    gives the rate equations

    .. math::

        \\begin{align}
            \\frac{d [X]}{d t} &= 1 + [X]^2 [Y] - 3 [X] - [X] + s_X \\\\
            \\frac{d [Y]}{d t} &= -[X]^2 [Y] + 3 [X] + s_Y
        \\end{align}

    Parameters
    ----------
    reactions : dict[str, float]
        reaction equations and their rate constants
    initial_value : dict[str, float], None
        initial concentrations, species that are not listed start at zero

    Attributes
    ----------
    species : list[str]
        species in the order of the states, inputs and outputs
    """

    #the species, and with them the ports, come from the reactions
    port_parameters = ("reactions",)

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
