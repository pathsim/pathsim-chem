########################################################################################
##
##                                  TESTS FOR
##                            'process.mass_action.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection
from pathsim.blocks import Constant
from pathsim.solvers import RKCK54

from pathsim_chem.process import MassActionKinetics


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

def rhs(block, x, u=None):
    """Right hand side of the block at concentrations 'x' and source rates 'u'."""
    x = np.asarray(x, dtype=float)
    u = np.zeros_like(x) if u is None else np.asarray(u, dtype=float)
    return block.op_dyn(x, u, 0.0)


def simulate(blocks, connections, block, duration):
    """Simulate to 'duration' and return the concentrations of 'block'."""
    sim = Simulation(
        blocks, connections, Solver=RKCK54,
        tolerance_lte_abs=TOL_LTE, tolerance_lte_rel=TOL_LTE, log=False,
        )
    sim.run(duration)
    return block.engine.state


# TESTS ================================================================================

class TestMassActionEquations(unittest.TestCase):
    """Species, ports and rate equations from the reaction equations."""

    def test_ports(self):
        R = MassActionKinetics(
            reactions={"A + B -> C": 0.5, "C -> A + B": 0.1, "C -> D": 2.0},
            initial_value={"B": 1.0, "D": 0.5},
            )
        self.assertEqual(R.species, ["A", "B", "C", "D"])
        self.assertEqual(R.input_port_labels, {"A": 0, "B": 1, "C": 2, "D": 3})
        self.assertEqual(R.output_port_labels, {"A": 0, "B": 1, "C": 2, "D": 3})
        np.testing.assert_array_equal(R.initial_value, [0.0, 1.0, 0.0, 0.5])
        self.assertEqual(MassActionKinetics.info()["port_parameters"], ("reactions",))

    def test_coefficients(self):
        """Coefficients before the species, with or without space, add up for
        a species that appears twice on one side."""
        R = MassActionKinetics({"A + A -> 0.5 B + 1.5B": 3.0})
        np.testing.assert_allclose(rhs(R, [2.0, 0.0]), [-2*3.0*4.0, 2*3.0*4.0])

    def test_internal_source_and_decay(self):
        """'-> A' is a source with rate k and 'A ->' a decay with rate k [A]."""
        R = MassActionKinetics({"-> A": 2.0, "A ->": 0.5})
        np.testing.assert_allclose(rhs(R, [3.0]), [2.0 - 0.5*3.0])

    def test_external_source(self):
        """The input of a species adds its source rate."""
        R = MassActionKinetics({"A -> B": 0.5})
        np.testing.assert_allclose(rhs(R, [3.0, 1.0], [0.2, -0.1]), [-1.5 + 0.2, 1.5 - 0.1])

    def test_reversible_pair(self):
        """A reversible reaction as forward and backward reaction."""
        k1, k2, k3 = 1.3, 0.7, 2.1
        R = MassActionKinetics({"A + B -> C": k1, "C -> A + B": k2, "2 C -> D": k3})
        A, B, C = 1.5, 3.2, 0.8
        s = np.array([0.1, 0.2, 0.3, 0.4])
        dA = -k1*A*B + k2*C
        np.testing.assert_allclose(
            rhs(R, [A, B, C, 0.0], s),
            np.array([dA, dA, k1*A*B - k2*C - 2*k3*C**2, k3*C**2]) + s,
            )

    def test_docstring_example(self):
        """The Brusselator of the docstring and its rate equations."""
        R = MassActionKinetics(
            reactions={"-> X": 1.0, "2 X + Y -> 3 X": 1.0, "X -> Y": 3.0, "X ->": 1.0},
            initial_value={"X": 1.0, "Y": 1.0},
            )
        X, Y, s = 0.8, 1.7, np.array([0.1, 0.2])
        np.testing.assert_allclose(
            rhs(R, [X, Y], s),
            np.array([1 + X**2*Y - 3*X - X, -X**2*Y + 3*X]) + s,
            )

    def test_errors(self):
        with self.assertRaises(ValueError):
            MassActionKinetics({"A = B": 1.0})
        with self.assertRaises(ValueError):
            MassActionKinetics({"A -> B -> C": 1.0})
        with self.assertRaises(ValueError):
            MassActionKinetics({"A + -> B": 1.0})
        with self.assertRaises(ValueError):
            MassActionKinetics({"0 A -> B": 1.0})
        with self.assertRaises(ValueError):
            MassActionKinetics({"A -> B": 1.0}, initial_value={"C": 1.0})
        with self.assertRaises(ValueError):
            MassActionKinetics({})


class TestMassActionTextbook(unittest.TestCase):
    """Rate equations of the Brusselator and the Oregonator from the chapter
    'Chemical reactions' of the open textbook 'Mathematical Modeling'
    (University of Arizona), with distinct rate constants and the constant
    concentrations [A] and [B] in the rate constants."""

    def test_brusselator(self):
        k1, k2, k3, k4, A, B = 1.3, 0.7, 2.1, 0.4, 1.5, 3.2
        R = MassActionKinetics({
            "-> X": k1*A,
            "2 X + Y -> 3 X": k2,
            "X -> Y": k3*B,
            "X ->": k4,
            })
        self.assertEqual(R.species, ["X", "Y"])

        X, Y = 0.8, 1.7
        dX = k1*A + k2*X**2*Y - k3*B*X - k4*X
        dY = -k2*X**2*Y + k3*B*X
        np.testing.assert_allclose(rhs(R, [X, Y]), [dX, dY])

    def test_oregonator(self):
        k1, k2, k3, k4, k5, f, A, B = 1.3, 0.7, 2.1, 0.4, 0.9, 0.5, 1.5, 3.2
        R = MassActionKinetics({
            "Y -> X": k1*A,
            "X + Y -> P": k2,
            "X -> 2 X + Z": k3*B,
            "2 X -> Q": k4,
            f"Z -> {f} Y": k5,
            })
        self.assertEqual(R.species, ["Y", "X", "P", "Z", "Q"])

        X, Y, Z = 0.8, 1.7, 0.6
        dX = k1*A*Y - k2*X*Y + k3*B*X - 2*k4*X**2
        dY = -k1*A*Y - k2*X*Y + k5*f*Z
        dZ = k3*B*X - k5*Z
        np.testing.assert_allclose(
            rhs(R, [Y, X, 0.0, Z, 0.0]),
            [dY, dX, k2*X*Y, dZ, k4*X**2],
            )


class TestMassActionJacobian(unittest.TestCase):
    """Analytic jacobian against central differences of the rate equations."""

    def test_jacobian(self):
        R = MassActionKinetics({
            "Y -> X": 1.3,
            "X + Y -> P": 0.7,
            "P -> X + Y": 0.35,
            "2 X -> 3 X + Z": 2.1,
            "2 X -> Q": 0.4,
            "Z -> 0.5 Y": 0.9,
            "-> Y": 0.2,
            "Q ->": 0.6,
            })
        x = np.array([1.7, 0.8, 0.3, 0.6, 0.1])
        u = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        J = R.op_dyn.jac_x(x, u, 0.0)
        J_fd = np.zeros_like(J)
        for i in range(len(x)):
            dx = np.zeros_like(x)
            dx[i] = FD_STEP * x[i]
            J_fd[:, i] = (rhs(R, x + dx, u) - rhs(R, x - dx, u)) / (2*dx[i])

        np.testing.assert_allclose(J, J_fd, rtol=TOL_FD, atol=TOL_FD*np.abs(J).max())

    def test_jacobian_zero_concentration(self):
        """The jacobian is finite where a reactant has zero concentration."""
        R = MassActionKinetics({"A + B -> C": 0.5, "2 A -> D": 0.3})
        J = R.op_dyn.jac_x(np.array([0.0, 2.0, 0.0, 0.0]), np.zeros(4), 0.0)
        np.testing.assert_allclose(J[:, 0], [-0.5*2.0, -0.5*2.0, 0.5*2.0, 0.0])
        np.testing.assert_allclose(J[:, 1], [0.0, 0.0, 0.0, 0.0])


class TestMassActionAnalytic(unittest.TestCase):
    """Simulated concentrations against the analytic solutions."""

    def test_first_order(self):
        """A -> B, A = A0 exp(-k t)"""
        k, A0, T = 0.8, 2.0, 3.0
        R = MassActionKinetics({"A -> B": k}, initial_value={"A": A0})
        A, B = simulate([R], [], R, T)
        A_ref = A0*np.exp(-k*T)
        np.testing.assert_allclose([A, B], [A_ref, A0 - A_ref], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_second_order(self):
        """2 A -> C, 1/A = 1/A0 + 2 k t"""
        k, A0, T = 0.3, 2.0, 3.0
        R = MassActionKinetics({"2 A -> C": k}, initial_value={"A": A0})
        A, C = simulate([R], [], R, T)
        A_ref = 1/(1/A0 + 2*k*T)
        np.testing.assert_allclose([A, C], [A_ref, (A0 - A_ref)/2], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_reversible(self):
        """A -> B and B -> A relax exponentially with k_f + k_r to the
        equilibrium A/B = k_r/k_f"""
        kf, kr, A0, B0, T = 0.8, 0.3, 2.0, 0.5, 3.0
        R = MassActionKinetics({"A -> B": kf, "B -> A": kr}, initial_value={"A": A0, "B": B0})
        A, B = simulate([R], [], R, T)
        A_eq = kr*(A0 + B0)/(kf + kr)
        A_ref = A_eq + (A0 - A_eq)*np.exp(-(kf + kr)*T)
        np.testing.assert_allclose([A, B], [A_ref, A0 + B0 - A_ref], rtol=0, atol=TOL_ANALYTIC*A0)

    def test_external_source(self):
        """A -> with the source rate s at the input, A relaxes exponentially
        with k to s/k"""
        k, s, A0, T = 0.8, 0.6, 2.0, 3.0
        R = MassActionKinetics({"A ->": k}, initial_value={"A": A0})
        S = Constant(s)
        (A,) = simulate([R, S], [Connection(S, R["A"])], R, T)
        A_ref = s/k + (A0 - s/k)*np.exp(-k*T)
        np.testing.assert_allclose(A, A_ref, rtol=0, atol=TOL_ANALYTIC*A0)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
