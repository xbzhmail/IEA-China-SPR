"""Section 3.4, footnote 5. Compare the two low-risk Case II equilibria."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from model import evaluate, experiments


ROOT = Path(__file__).resolve().parent


def alternative(case_ii):
    """Same economic parameters as Case II, different numerical continuation."""
    return replace(case_ii, name="p10_case2_second")


def verify(reported, other, committed):
    """Check the footnote with the same Case III policy in both comparisons."""
    np.testing.assert_allclose(reported.normal, other.normal, rtol=0, atol=1e-7)
    savings = [(two.cost - committed.cost).sum() for two in (reported, other)]
    if not 0 < savings[0] < savings[1]:
        raise ValueError("The equilibrium comparison differs from footnote 5. "
                         "Check the selected policies and solver logs.")
    print("Section 3.4, footnote 5 (low-risk Case II)")
    print("  Normal-year SPRs in both equilibria (IEA / China): "
          "%.0f / %.0f million barrels" % tuple(reported.normal))
    print("  Joint saving from the commitment (reported / alternative): "
          "USD %.2f / %.2f billion" % tuple(savings))
    print("  Largest unilateral gain in the alternative equilibrium: USD %.7f" % other.gain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", action="store_true",
                        help="Check all three policies from rebuilt/ instead of equilibria/.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run Python without -O so all model checks are enabled.")
    folder = ROOT / ("rebuilt" if args.rebuilt else "equilibria")
    specs = {s.name: s for s in experiments()}
    case_ii = specs["p10_case2"]
    verify(evaluate(case_ii, folder), evaluate(alternative(case_ii), folder),
           evaluate(specs["p10_case3"], folder))


if __name__ == "__main__":
    main()
