"""Locate test data: bundled fixtures vs real datasets kept in examples/."""
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
PY_DIR = os.path.dirname(TESTS)                     # python/
REPO = os.path.dirname(PY_DIR)                      # MSE-Mathematica/
FIXTURES = os.path.join(TESTS, "data")
EXAMPLES = os.path.join(REPO, "examples")

if PY_DIR not in sys.path:
    sys.path.insert(0, PY_DIR)                      # makes `import msegpu` work


def fixture(name):
    return os.path.join(FIXTURES, name)


def example(name):
    """Real-data file; the whole suite SKIPs (exit 0) when it is absent."""
    p = os.path.join(EXAMPLES, name)
    if not os.path.exists(p):
        print(f"SKIP: {p} not found")
        sys.exit(0)
    return p
