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

#arrows of irreversible and reversible reactions
ARROW_IRREVERSIBLE = "->"
ARROW_REVERSIBLE = "<=>"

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


def _parse_reaction(equation, k):
    """Parse a reaction equation and its rate constants into a list of
    irreversible reactions '(reactants, products, k)'. A reversible reaction
    is the forward and the backward reaction.
    """
    if ARROW_REVERSIBLE in equation:
        if not (isinstance(k, tuple) and len(k) == 2):
            raise ValueError(f"reversible reaction '{equation}' needs '(k_f, k_r)' but has {k!r}")
        left, right = equation.split(ARROW_REVERSIBLE)
        reactants, products = _parse_side(left, equation), _parse_side(right, equation)
        k_f, k_r = k
        return [(reactants, products, k_f), (products, reactants, k_r)]

    if ARROW_IRREVERSIBLE in equation:
        if isinstance(k, tuple):
            raise ValueError(f"irreversible reaction '{equation}' needs one rate constant but has {k!r}")
        left, right = equation.split(ARROW_IRREVERSIBLE)
        return [(_parse_side(left, equation), _parse_side(right, equation), k)]

    raise ValueError(f"reaction '{equation}' has no '{ARROW_IRREVERSIBLE}' or '{ARROW_REVERSIBLE}'")


# BLOCKS ================================================================================

class Reactions(DynamicalSystem):
    """Chemical reaction network with mass-action kinetics.

    The block assembles the rate equations of the species concentrations from
    reaction equations and rate constants. The rate of reaction :math:`j` is
    the law of mass action

    .. math::

        r_j = k_j \\prod_i c_i^{\\nu_{ij}}

    with the concentrations :math:`c_i` and the stoichiometric coefficients
    :math:`\\nu_{ij}` of the reactants. Every reaction changes a species by
    its net stoichiometric coefficient times the rate, and the rates of change
    of all reactions add up:

    .. math::

        \\frac{d c_i}{d t} = \\sum_j (\\nu'_{ij} - \\nu_{ij}) \\, r_j

    with the coefficients :math:`\\nu'_{ij}` of the products. A reversible
    reaction is a forward reaction with :math:`k_f` and a backward reaction
    with :math:`k_r`.

    Reactions are written as ``"A + 2 B -> C"`` and reversible reactions as
    ``"A + B <=> C"``. A coefficient stands before its species and defaults to
    one. A side can be empty, so ``"-> A"`` is a constant source of A and
    ``"A ->"`` is a decay of A.

    A rate constant is a number, or a string that names an input port. A
    rate constant from an input port can depend on time or on temperature,
    for example from a ``KineticRateConstant`` block.

    The species in ``inputs`` have imposed concentrations and are input
    ports. All other species are states and output ports, in the order of
    their first appearance in the reactions.

    All quantities are in SI units. Concentrations are in mol/m^3, and the
    rate constant of a reaction of total order :math:`n` is in
    (m^3/mol)^(n-1)/s.

    Example
    -------
    The Brusselator with the imposed concentrations of A and B and a rate
    constant ``k3`` from an input port. The products D and E do not react,
    so they are left out of the equations and are not states:

    .. code-block:: python

        Reactions(
            reactions={
                "A -> X": 1.0,
                "2 X + Y -> 3 X": 1.0,
                "B + X -> Y": "k3",
                "X ->": 1.0,
            },
            inputs=["A", "B"],
            initial_value={"X": 1.0, "Y": 1.0},
        )

    Parameters
    ----------
    reactions : dict[str, float | str | tuple]
        Reaction equations and their rate constants. An irreversible reaction
        has one rate constant and a reversible reaction has ``(k_f, k_r)``.
        A rate constant is a number or the name of an input port.
    inputs : list[str]
        Species with imposed concentrations, which are input ports [mol/m^3].
    initial_value : dict[str, float]
        Initial concentrations of the species that are states [mol/m^3].
        Species that are not listed start at zero.

    Attributes
    ----------
    species : list[str]
        Species that are states, in the order of the output ports.
    """

    def __init__(self, reactions, inputs=None, initial_value=None):

        inputs = list(inputs or [])
        initial_value = dict(initial_value or {})

        #irreversible reactions, a reversible reaction is two of them
        parsed = [r for eq, k in reactions.items() for r in _parse_reaction(eq, k)]
        if not parsed:
            raise ValueError("'reactions' is empty")

        #all species in order of appearance
        names = []
        for reactants, products, _ in parsed:
            for name in (*reactants, *products):
                if name not in names:
                    names.append(name)

        for name in inputs:
            if name not in names:
                raise ValueError(f"input species '{name}' is not in any reaction")
        self.species = [name for name in names if name not in inputs]
        if not self.species:
            raise ValueError("all species are inputs, so the block has no states")
        for name in initial_value:
            if name not in self.species:
                raise ValueError(f"'initial_value' has '{name}', which is not a state species")

        #rate constants from input ports, in order of appearance
        rate_ports = []
        for _, _, k in parsed:
            if isinstance(k, str) and k not in rate_ports:
                rate_ports.append(k)
        for name in rate_ports:
            if name in names:
                raise ValueError(f"rate constant port '{name}' has the name of a species")

        #ports, the species with imposed concentration and the rate constants
        port_names = inputs + rate_ports
        self.input_port_labels = {name: i for i, name in enumerate(port_names)}
        self.output_port_labels = {name: i for i, name in enumerate(self.species)}

        #concentrations are the imposed species and then the states
        order = inputs + self.species
        index = {name: i for i, name in enumerate(order)}
        n_in, n_c, n_r = len(inputs), len(order), len(parsed)

        #reactant orders and net stoichiometry, species x reactions
        orders = np.zeros((n_c, n_r))
        net = np.zeros((n_c, n_r))
        for j, (reactants, products, _) in enumerate(parsed):
            for name, nu in reactants.items():
                orders[index[name], j] = nu
                net[index[name], j] -= nu
            for name, nu in products.items():
                net[index[name], j] += nu

        #rate equations of the states only
        net_states = net[n_in:]

        #constant rate constants and the ports of the others
        k_const = np.array([0.0 if isinstance(k, str) else float(k) for *_, k in parsed])
        k_port = [(j, port_names.index(k)) for j, (*_, k) in enumerate(parsed) if isinstance(k, str)]

        def _rate_constants(u):
            k = k_const.copy()
            for j, p in k_port:
                k[j] = u[p]
            return k

        def _concentrations(x, u):
            return np.concatenate([u[:n_in], np.atleast_1d(x)])

        def _fn_d(x, u, t):
            c = _concentrations(x, u)
            rates = _rate_constants(u) * np.prod(c[:, None]**orders, axis=0)
            return net_states @ rates

        #jacobian, rates differentiated with respect to the states
        def _jc_d(x, u, t):
            c = _concentrations(x, u)
            k = _rate_constants(u)
            powers = c[:, None]**orders
            drates = np.zeros((n_r, n_c - n_in))
            for i in range(n_in, n_c):
                reacts = orders[i] > 0
                if not reacts.any():
                    continue
                factors = powers.copy()
                factors[i, reacts] = orders[i, reacts] * c[i]**(orders[i, reacts] - 1)
                factors[i, ~reacts] = 0.0
                drates[:, i - n_in] = k * np.prod(factors, axis=0)
            return net_states @ drates

        #outputs are the concentrations of the states
        def _fn_a(x, u, t):
            return np.atleast_1d(x).copy()

        super().__init__(
            func_dyn=_fn_d,
            jac_dyn=_jc_d,
            func_alg=_fn_a,
            initial_value=np.array([float(initial_value.get(name, 0.0)) for name in self.species]),
        )
