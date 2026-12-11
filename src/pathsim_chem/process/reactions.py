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
    ``"A + A -> B"`` is the same reaction as ``"2 A -> B"``.

    A side can be empty. ``"-> A"`` is a source of A with the constant rate
    :math:`k`, and ``"A ->"`` is a decay of A with the rate :math:`k [A]`.

    Every reaction has one direction. A reversible reaction is written as two
    reactions, the forward and the backward reaction, each with its own rate
    constant, for example ``{"A + B -> C": k_f, "C -> A + B": k_r}``.

    Rate constants
    --------------
    Every reaction equation maps to its rate constant. A number is a constant
    rate constant. A string is the name of an input port that supplies the
    rate constant during the simulation, for example a time dependent rate
    constant from a ``Source`` or a temperature dependent one from a
    ``KineticRateConstant``. Reactions with the same port name share the port.

    Rate equations
    --------------
    The reactions are elementary, so the reaction orders are the
    stoichiometric coefficients of the reactants. With the concentrations
    :math:`c_i` and the coefficients :math:`\\nu_{ij}` of species :math:`i`
    among the reactants and :math:`\\nu'_{ij}` among the products of reaction
    :math:`j`, the rate of reaction :math:`j` is the law of mass action

    .. math::

        r_j = k_j \\prod_i c_i^{\\nu_{ij}}

    Every reaction changes a species by its net coefficient times the rate,
    and the changes of all reactions add up:

    .. math::

        \\frac{d c_i}{d t} = \\sum_j (\\nu'_{ij} - \\nu_{ij}) \\, r_j

    For example, ``{"A + B -> C": k1, "C -> A + B": k2, "2 C -> D": k3}``
    gives the rate equations

    .. math::

        \\begin{align}
            \\frac{d [A]}{d t} &= -k_1 [A] [B] + k_2 [C] \\\\
            \\frac{d [B]}{d t} &= -k_1 [A] [B] + k_2 [C] \\\\
            \\frac{d [C]}{d t} &= k_1 [A] [B] - k_2 [C] - 2 k_3 [C]^2 \\\\
            \\frac{d [D]}{d t} &= k_3 [C]^2
        \\end{align}

    The block assembles the jacobian of the rate equations with respect to
    the states analytically, for the implicit solvers.

    Species and ports
    -----------------
    The species in ``inputs`` have imposed concentrations. They are input
    ports and enter the rates, but they have no rate equation. All other
    species are states with the initial concentrations from
    ``initial_value``, and they are the output ports.

    The output ports are ordered by the first appearance of the species in
    the reactions, from the first to the last reaction and from left to right
    within a reaction. The input ports are the species in ``inputs`` in the
    given order, followed by the rate constant ports in the order of their
    first appearance.

    All quantities are in SI units. Concentrations are in mol/m^3, and the
    rate constant of a reaction with the total reactant order :math:`n` is in
    (m^3/mol)^(n-1)/s, so the rate constant of a source ``"-> A"`` is in
    mol/(m^3 s).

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

    The input ports are ``A``, ``B`` and ``k3``, and the output ports are
    ``X`` and ``Y``.

    Parameters
    ----------
    reactions : dict[str, float | str]
        Reaction equations and their rate constants. A rate constant is a
        number or the name of an input port.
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

        #reactants, products and rate constant of every reaction
        parsed = [(*_parse_reaction(eq), k) for eq, k in reactions.items()]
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
