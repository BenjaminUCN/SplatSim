"""Corre tests/ con unittest como en CI (.github/workflows/tests.yml): un módulo de test que importa una
dependencia del lab que el runner no tiene (gello, pybullet, viser, lerobot, open3d...), al cargarlo o
dentro de un test, se cuenta como saltado en vez de error. Un módulo propio que falta (splatsim, scripts, tests) sigue siendo error.

    python tests/run_ci.py [-v]
"""
import importlib
import os
import sys
import unittest

OWN = ("splatsim", "scripts", "tests")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name: str) -> unittest.TestSuite:
    try:
        return unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module(name))
    except ModuleNotFoundError as e:
        missing = lab_module(e)
        if not missing:
            raise

        def skipped(self, msg=f"falta el módulo {missing!r} (dependencia del lab)"):
            raise unittest.SkipTest(msg)
        return unittest.TestSuite([type(name, (unittest.TestCase,), {"test_import": skipped})("test_import")])
    except BaseException as e:      # unittest.SkipTest o pytest.importorskip (pytest...Skipped)
        if not isinstance(e, unittest.SkipTest) and type(e).__name__ != "Skipped":
            raise

        def skipped(self, msg=str(e)):
            raise unittest.SkipTest(msg)
        return unittest.TestSuite([type(name, (unittest.TestCase,), {"test_import": skipped})("test_import")])


def lab_module(exc) -> str | None:
    """El módulo de terceros que falta si exc es un ModuleNotFoundError de una dependencia del lab."""
    if isinstance(exc, ModuleNotFoundError):
        missing = (exc.name or "").split(".")[0]
        if missing and missing not in OWN and not missing.startswith("test_"):
            return missing
    return None


class Result(unittest.TextTestResult):
    """Un test que falla al importar una dependencia del lab dentro del método cuenta como saltado."""

    def addError(self, test, err):
        missing = lab_module(err[1])
        if missing:
            self.addSkip(test, f"falta el módulo {missing!r} (dependencia del lab)")
        else:
            super().addError(test, err)


def main() -> int:
    sys.path.insert(0, HERE)
    sys.path.insert(1, os.path.dirname(HERE))
    names = sorted(f[:-3] for f in os.listdir(HERE) if f.startswith("test_") and f.endswith(".py"))
    suite = unittest.TestSuite(load(n) for n in names)
    verbosity = 2 if "-v" in sys.argv else 1
    result = unittest.TextTestRunner(verbosity=verbosity, resultclass=Result).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
