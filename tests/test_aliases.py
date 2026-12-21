########################################################################################
##
##                                  TESTS FOR
##                  deprecated aliases of the general blocks
##
########################################################################################

# IMPORTS ==============================================================================

import inspect
import importlib
import pkgutil
import unittest
import warnings

import numpy as np

from pathsim.blocks import Block

import pathsim_chem
import pathsim_chem.thermodynamics
import pathsim_chem.tritium

from pathsim_chem.thermodynamics import ExtendedAntoine, DIPPR5, PowerMean
from pathsim_chem.tritium import ResidenceTime


# CASES ================================================================================

#mole fractions, molecular weights and molar volumes of the averages
X = np.array([0.2, 0.3, 0.5])
W = np.array([2.0, 3.0, 4.0])
M = np.array([2.016, 28.014, 44.01])
V = np.array([0.028, 0.035, 0.094])


def normalised(w):
    return w / np.sum(w)


#alias name -> (alias arguments, general block, old input and output port labels)
CORRELATIONS = {
    "Antoine": (
        (23.2256, 3835.18, -45.343),
        ExtendedAntoine(23.2256, -3835.18, -45.343),
        {"T": 0}, {"value": 0}),
    "Kirchhoff": (
        (73.649, 7258.2, 7.3037),
        ExtendedAntoine(73.649, -7258.2, 0.0, 0.0, -7.3037),
        {"T": 0}, {"value": 0}),
    "ExtendedKirchhoff": (
        (73.0, -7000.0, -7.0, 1e-6, 2.0),
        ExtendedAntoine(73.0, -7000.0, 0.0, 0.0, -7.0, 1e-6, 2.0),
        {"T": 0}, {"value": 0}),
    "HenryConstant": (
        (10.0, -2000.0, 1.5, -0.001),
        ExtendedAntoine(10.0, -2000.0, 0.0, -0.001, 1.5),
        {"T": 0}, {"H": 0}),
    "KineticRateConstant": (
        (25.0, -8000.0, 0.5, -0.001),
        ExtendedAntoine(25.0, -8000.0, 0.0, -0.001, 0.5),
        {"T": 0}, {"k": 0}),
    "Sutherland": (
        (1.458e-6, 110.4),
        DIPPR5(1.458e-6, 0.5, 110.4, 0.0),
        {"T": 0}, {"value": 0}),
}

AVERAGES = {
    "MolarAverage": ((X,), PowerMean(X, 1)),
    "MassAverage": ((W,), PowerMean(normalised(W), 1)),
    "LogMolarAverage": ((X,), PowerMean(X, 0)),
    "LogMassAverage": ((W,), PowerMean(normalised(W), 0)),
    "VolumeAverage": ((X,), PowerMean(X, -1)),
    "ViscosityAverage": ((X, M), PowerMean(normalised(X * np.sqrt(M)), 1)),
    "DIPPRSurfaceTension": ((X, V), PowerMean(normalised(X * V), 0.25)),
}

#the aliases of all subpackages
ALIASES = {**pathsim_chem.thermodynamics._ALIASES, **pathsim_chem.tritium._ALIASES}


# HELPERS ==============================================================================

def alias(name, *args):
    """Instance of the alias, its deprecation warning is tested separately"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return getattr(pathsim_chem, name)(*args)


def evaluate(block, *values):
    """Outputs of an algebraic block for the input values"""
    for i, v in enumerate(values):
        block.inputs[i] = v
    block.update(None)
    return block.outputs.to_array()


# TESTS ================================================================================

class TestAliases(unittest.TestCase):
    """
    The aliases construct the general block with the parameters of the special
    case, so they evaluate exactly as the general block
    """

    def test_correlations(self):
        for name, (args, general, _, _) in CORRELATIONS.items():
            with self.subTest(alias=name):
                block = alias(name, *args)
                for T in np.linspace(250.0, 650.0, 17):
                    np.testing.assert_array_equal(evaluate(block, T), evaluate(general, T))


    def test_averages(self):
        rng = np.random.default_rng(1)
        for name, (args, general) in AVERAGES.items():
            with self.subTest(alias=name):
                block = alias(name, *args)
                for values in rng.uniform(0.01, 100.0, size=(20, 3)):
                    np.testing.assert_array_equal(evaluate(block, *values), evaluate(general, *values))


    def test_process(self):
        for tau in (0.1, 1.0, 12.5):
            P = alias("Process", tau, 3.0, 0.4)
            R = ResidenceTime(tau, 1, [1, 1 / tau], 3.0, 0.4)
            self.assertEqual(P.initial_value, R.initial_value)
            for x in (-2.0, 0.0, 3.0):
                for u in ([0.0], [1.5], [0.3, -2.0, 7.0]):
                    u = np.array(u)
                    self.assertEqual(P.op_dyn(x, u, 0), R.op_dyn(x, u, 0))
                    np.testing.assert_array_equal(P.op_alg(x, u, 0), R.op_alg(x, u, 0))


    def test_ports(self):
        #old port labels
        for name, (_, _, inputs, outputs) in CORRELATIONS.items():
            with self.subTest(alias=name):
                cls = getattr(pathsim_chem, name)
                self.assertEqual(cls.input_port_labels, inputs)
                self.assertEqual(cls.output_port_labels, outputs)
        for name in AVERAGES:
            with self.subTest(alias=name):
                cls = getattr(pathsim_chem, name)
                self.assertIsNone(cls.input_port_labels)
                self.assertEqual(cls.output_port_labels, {"average": 0})
        self.assertEqual(pathsim_chem.Process.output_port_labels, {"x": 0, "x/tau": 1})


    def test_deprecation_warning(self):
        args = {name: case[0] for name, case in {**CORRELATIONS, **AVERAGES}.items()}
        args["Process"] = ()
        self.assertEqual(set(args), set(ALIASES))
        for name, a in args.items():
            with self.subTest(alias=name):
                with self.assertWarns(DeprecationWarning):
                    getattr(pathsim_chem, name)(*a)


class TestAliasesNotRegistered(unittest.TestCase):
    """
    The aliases resolve from the package and the subpackages by name, as
    PathView loads blocks, but they are not listed as blocks of the package
    """

    def test_resolved_by_name(self):
        for name, module in ALIASES.items():
            with self.subTest(alias=name):
                cls = getattr(pathsim_chem, name)
                self.assertEqual(cls.__name__, name)
                self.assertTrue(cls.__module__.endswith(module))
                self.assertIs(importlib.import_module(cls.__module__.rsplit(".", 1)[0]).__getattr__(name), cls)


    def test_not_listed(self):
        for name in ALIASES:
            with self.subTest(alias=name):
                self.assertNotIn(name, dir(pathsim_chem))
                self.assertNotIn(name, dir(pathsim_chem.thermodynamics))
                self.assertNotIn(name, dir(pathsim_chem.tritium))


    def test_every_block_listed_or_alias(self):
        #a block that is missing from the '__all__' of its module would be
        #missing from the block library
        listed = set(dir(pathsim_chem))
        for info in pkgutil.walk_packages(pathsim_chem.__path__, "pathsim_chem."):
            module = importlib.import_module(info.name)
            for name, obj in vars(module).items():
                if (inspect.isclass(obj) and issubclass(obj, Block)
                    and obj.__module__ == module.__name__ and not name.startswith("_")):
                    with self.subTest(block=name):
                        self.assertTrue(name in listed or name in ALIASES)
                        self.assertFalse(name in listed and name in ALIASES)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
