########################################################################################
##
##                                  TESTS FOR
##                            'process.reactions.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection
from pathsim.blocks import Constant, Source
from pathsim.solvers import RKCK54

from pathsim_chem.process import Reactions


# CONSTANTS ============================================================================

#local truncation error tolerances of the reference simulations
TOL_LTE = 1e-12

#bound of the simulated against the analytic concentrations, relative to the
#initial concentration, the global error of the runs with TOL_LTE is below it
TOL_ANALYTIC = 1e-8

#relative step and bound of the central differences against the analytic
#jacobian, the truncation error of central differences is O(h^2)
FD_STEP = 1e-6
TOL_FD = 1e-7


# HELPERS ==============================================================================

def rhs(block, x, u):
    """Right hand side of the block at states 'x' and inputs 'u'."""
    return block.op_dyn(np.asarray(x, dtype=float), np.asarray(u, dtype=float), 0.0)


def simulate(blocks, connections, block, duration):
    """Simulate to 'duration' and return the states of 'block'."""
    sim = Simulation(
        blocks, connections, Solver=RKCK54,
        tolerance_lte_abs=TOL_LTE, tolerance_lte_rel=TOL_LTE, log=False,
        )
    sim.run(duration)
    return block.engine.state


# TESTS ================================================================================

class TestReactionsPorts(unittest.TestCase):
    """Ports, states and initial values from the reactions."""

    def test_ports(self):
        R = Reactions(
            reactions={"A + B -> C": "kf", "C -> A + B": 0.1, "C -> D": 2.0, "D -> E": "k2"},
            inputs=["A"],
            initial_value={"B": 1.0, "D": 0.5},
            )
        self.assertEqual(R.species, ["B", "C", "D", "E"])
        self.assertEqual(R.input_port_labels, {"A": 0, "kf": 1, "k2": 2})
        self.assertEqual(R.output_port_labels, {"B": 0, "C": 1, "D": 2, "E": 3})
        np.testing.assert_array_equal(R.initial_value, [1.0, 0.0, 0.5, 0.0])

    def test_coefficients(self):
        """Coefficients before the species, with or without space, add up for
        a species that appears twice on one side."""
        R = Reactions({"A + A -> 0.5 B + 1.5B": 3.0}, initial_value={"A": 2.0})
        np.testing.assert_allclose(rhs(R, [2.0, 0.0], [0.0]), [-2*3.0*4.0, 2.0*3.0*4.0])

    def test_empty_sides(self):
        """'-> A' is a constant source and 'A ->' is a decay."""
        R = Reactions({"-> A": 2.0, "A ->": 0.5})
        np.testing.assert_allclose(rhs(R, [3.0], [0.0]), [2.0 - 0.5*3.0])

    def test_docstring_examples(self):
        """The rate equations and the ports of the examples in the docstring."""
        k1, k2, k3 = 1.3, 0.7, 2.1
        R = Reactions({"A + B -> C": k1, "C -> A + B": k2, "2 C -> D": k3})
        A, B, C = 1.5, 3.2, 0.8
        dA = -k1*A*B + k2*C
        np.testing.assert_allclose(
            rhs(R, [A, B, C, 0.0], [0.0]),
            [dA, dA, k1*A*B - k2*C - 2*k3*C**2, k3*C**2],
            )

        R = Reactions(
            reactions={"A -> X": 1.0, "2 X + Y -> 3 X": 1.0, "B + X -> Y": "k3", "X ->": 1.0},
            inputs=["A", "B"],
            initial_value={"X": 1.0, "Y": 1.0},
            )
        self.assertEqual(list(R.input_port_labels), ["A", "B", "k3"])
        self.assertEqual(list(R.output_port_labels), ["X", "Y"])

    def test_errors(self):
        with self.assertRaises(ValueError):
            Reactions({"A = B": 1.0})
        with self.assertRaises(ValueError):
            Reactions({"A + -> B": 1.0})
        with self.assertRaises(ValueError):
            Reactions({"A -> B -> C": 1.0})
        with self.assertRaises(ValueError):
            Reactions({"A -> B": 1.0}, inputs=["C"])
        with self.assertRaises(ValueError):
            Reactions({"A -> B": 1.0}, inputs=["A", "B"])
        with self.assertRaises(ValueError):
            Reactions({"A -> B": 1.0}, inputs=["A"], initial_value={"A": 1.0})
        with self.assertRaises(ValueError):
            Reactions({"A -> B": "A"})
        with self.assertRaises(ValueError):
            Reactions({})


class TestReactionsTextbook(unittest.TestCase):
    """Rate equations of the Brusselator and the Oregonator from the chapter
    'Chemical reactions' of the open textbook 'Mathematical Modeling'
    (University of Arizona), with distinct rate constants."""

    def test_brusselator(self):
        k1, k2, k3, k4 = 1.3, 0.7, 2.1, 0.4
        R = Reactions(
            reactions={
                "A -> X": k1,
                "2 X + Y -> 3 X": k2,
                "B + X -> Y + D": k3,
                "X -> E": k4,
                },
            inputs=["A", "B"],
            )
        self.assertEqual(R.species, ["X", "Y", "D", "E"])

        A, B, X, Y = 1.5, 3.2, 0.8, 1.7
        dX = k1*A + k2*X**2*Y - k3*B*X - k4*X
        dY = -k2*X**2*Y + k3*B*X
        np.testing.assert_allclose(rhs(R, [X, Y, 0.0, 0.0], [A, B]), [dX, dY, k3*B*X, k4*X])

    def test_oregonator(self):
        k1, k2, k3, k4, k5, f = 1.3, 0.7, 2.1, 0.4, 0.9, 0.5
        R = Reactions(
            reactions={
                "A + Y -> X": k1,
                "X + Y -> P": k2,
                "B + X -> 2 X + Z": k3,
                "2 X -> Q": k4,
                f"Z -> {f} Y": k5,
                },
            inputs=["A", "B"],
            )
        self.assertEqual(R.species, ["Y", "X", "P", "Z", "Q"])

        A, B, X, Y, Z = 1.5, 3.2, 0.8, 1.7, 0.6
        dX = k1*A*Y - k2*X*Y + k3*B*X - 2*k4*X**2
        dY = -k1*A*Y - k2*X*Y + k5*f*Z
        dZ = k3*B*X - k5*Z
        np.testing.assert_allclose(
            rhs(R, [Y, X, 0.0, Z, 0.0], [A, B]),
            [dY, dX, k2*X*Y, dZ, k4*X**2],
            )


class TestReactionsJacobian(unittest.TestCase):
    """Analytic jacobian against central differences of the rate equations."""

    def test_jacobian(self):
        R = Reactions(
            reactions={
                "A + Y -> X": 1.3,
                "X + Y -> P": 0.7,
                "P -> X + Y": "kr",
                "B + 2 X -> 3 X + Z": 2.1,
                "2 X -> Q": 0.4,
                "Z -> 0.5 Y": 0.9,
                "-> Y": 0.2,
                },
            inputs=["A", "B"],
            )
        x = np.array([1.7, 0.8, 0.3, 0.6, 0.1])
        u = np.array([1.5, 3.2, 0.35])

        J = R.op_dyn.jac_x(x, u, 0.0)
        J_fd = np.zeros_like(J)
        for i in range(len(x)):
            h = FD_STEP * x[i]
            dx = np.zeros_like(x)
            dx[i] = h
            J_fd[:, i] = (rhs(R, x + dx, u) - rhs(R, x - dx, u)) / (2*h)

        np.testing.assert_allclose(J, J_fd, rtol=TOL_FD, atol=TOL_FD*np.abs(J).max())


class TestReactionsAnalytic(unittest.TestCase):
    """Simulated concentrations against the analytic solutions."""

    def test_first_order(self):
        """A -> B, A = A0 exp(-k t)"""
        k, A0, T = 0.8, 2.0, 3.0
        R = Reactions({"A -> B": k}, initial_value={"A": A0})
        A, B = simulate([R], [], R, T)
        A_ref = A0*np.exp(-k*T)
        np.testing.assert_allclose([A, B], [A_ref, A0 - A_ref], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_second_order(self):
        """2 A -> C, 1/A = 1/A0 + 2 k t"""
        k, A0, T = 0.3, 2.0, 3.0
        R = Reactions({"2 A -> C": k}, initial_value={"A": A0})
        A, C = simulate([R], [], R, T)
        A_ref = 1/(1/A0 + 2*k*T)
        np.testing.assert_allclose([A, C], [A_ref, (A0 - A_ref)/2], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_reversible(self):
        """A -> B and B -> A relax exponentially with k_f + k_r to the
        equilibrium A/B = k_r/k_f"""
        kf, kr, A0, B0, T = 0.8, 0.3, 2.0, 0.5, 3.0
        R = Reactions({"A -> B": kf, "B -> A": kr}, initial_value={"A": A0, "B": B0})
        A, B = simulate([R], [], R, T)
        A_eq = kr*(A0 + B0)/(kf + kr)
        A_ref = A_eq + (A0 - A_eq)*np.exp(-(kf + kr)*T)
        np.testing.assert_allclose([A, B], [A_ref, A0 + B0 - A_ref], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_rate_constant_port(self):
        """A -> B with k = a t from an input port, A = A0 exp(-a t^2 / 2)"""
        a, A0, T = 0.5, 2.0, 2.0
        R = Reactions({"A -> B": "k"}, initial_value={"A": A0})
        S = Source(lambda t: a*t)
        A, B = simulate([R, S], [Connection(S, R["k"])], R, T)
        A_ref = A0*np.exp(-a*T**2/2)
        np.testing.assert_allclose([A, B], [A_ref, A0 - A_ref], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_input_species(self):
        """A + B -> C with imposed A, B = B0 exp(-k A t)"""
        k, A, B0, T = 0.4, 1.5, 2.0, 3.0
        R = Reactions({"A + B -> C": k}, inputs=["A"], initial_value={"B": B0})
        C_A = Constant(A)
        B, C = simulate([R, C_A], [Connection(C_A, R["A"])], R, T)
        B_ref = B0*np.exp(-k*A*T)
        np.testing.assert_allclose([B, C], [B_ref, B0 - B_ref], rtol=0, atol=TOL_ANALYTIC*B0)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
