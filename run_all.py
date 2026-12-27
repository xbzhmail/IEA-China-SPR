"""Reproduce the numerical results and figures for Sections 3.4 and 4."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import savemat
from model import SCENARIOS, TARGETS, evaluate, experiments
from second_equilibrium import alternative, verify

ROOT = Path(__file__).resolve().parent
CASES = ["I", "II", "III", "IV", "V"]


def write_csv(folder, name, headers, rows):
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers.split())
        writer.writerows(rows)


def change(a, b):
    d = a.cost - b.cost
    return np.r_[d, d.sum()]


def money(values):
    return [f"{v:+.2f}" if abs(v) >= 0.005 else "0.00" for v in values]


def compare(a, b):
    np.testing.assert_allclose(a.normal, b.normal, rtol=0, atol=1e-7)
    np.testing.assert_allclose(a.mean, b.mean, rtol=0, atol=1e-7)
    np.testing.assert_allclose(a.cost, b.cost, rtol=0, atol=1e-8)


def latex_rows(folder, number, rows):
    """Body rows for a LaTeX tabular environment, with the paper's precision."""
    lines = []
    for row in rows:
        if number == 4:
            name, metric, *values = row
            if metric == "Normal years":
                lines.append(r"\multicolumn{5}{l}{" + name + r" scenario} \\")
            cells = [metric, *values]
        else:
            cells = [row[0] + " scenario"] + ["$" + v + "$" for v in row[1:]]
        lines.append(" & ".join(cells) + r" \\")
    (folder / f"table{number}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(out, folder):
    tables = [[], [], []]
    tests, timing, rules = [], [], []
    for key, (name, _, _) in SCENARIOS.items():
        one, two, three, four, five = [out[f"{key}_case{n}"] for n in range(1, 6)]
        compare(four, five)
        if key in ["p20", "p10"]:
            np.testing.assert_array_equal(four.paths, five.paths)
            paths = []
            for roman, y in zip(CASES, [one, two, three, four, five]):
                for year, stocks in enumerate(y.paths.transpose(1, 0, 2), 2026):
                    paths.append([roman, year, *stocks.flatten()])
            write_csv(
                folder,
                "fig1_paths" if key == "p20" else "fig2_paths_lowrisk",
                "case year IEA_normal China_normal IEA_shock China_shock",
                paths,
            )
        for label, metric in [("Normal years", "normal"), ("Long-run average", "mean")]:
            cells = []
            for y in (one, two, three, four):
                u, w = getattr(y, metric)
                cells.append(f"{u:,.0f} / {w:,.0f}")
            tables[0].append([name, label, *cells])
        before, after = change(two, four)[2], change(three, five)[2]
        d = change(three, two)
        parts = three.parts - two.parts
        np.testing.assert_allclose([after - before, parts.sum()], d[2], atol=1e-8)
        tables[1].append([name, *money(d), f"{before:.2f}", f"{after:.2f}"])
        tables[2].append([name, *money(parts)])
        timing.append([name, "Leadership (II minus I)", *money(change(two, one))])
        if key != "he":
            timing.append(
                [
                    name,
                    "Commitment under simultaneous moves (relative to I)",
                    *money(change(out[key + "_simultaneous"], one)),
                ]
            )
        for variant, ref, label, roman in [
            ("target_case3", three, "Target and replenishment", "III"),
            ("release", two, "Minimum release", "II"),
        ]:
            compare(out[key + "_" + variant], ref)
            rules.append([name, label, roman, "Yes", "Yes", "Yes"])
    headers = [
        "scenario measure I.Nash II.Stackelberg III.Stackelberg_with_commitment IV_and_V.Cooperation",
        "scenario IEA China Joint Without With",
        "scenario IEA_exposure IEA_transactions IEA_holding China_exposure China_transactions China_holding",
    ]
    for i, rows in enumerate(tables):
        write_csv(folder, "table" + str(i + 4), headers[i], rows)
        latex_rows(folder, i + 4, rows)
    for h, prefix in [(1.50, "p10"), (2.50, "p10h250")]:
        tests.append([f"{h:.2f}", *money(change(out[prefix + "_case3"], out[prefix + "_case2"]))])
    write_csv(folder, "holding_costs", "IEA_unit_cost IEA China Joint", tests)
    write_csv(
        folder,
        "commitment_components",
        "scenario rule comparison_case same_normal_stocks same_average_stocks same_costs",
        rules,
    )
    write_csv(folder, "timing", "scenario comparison IEA China Joint", timing)
    targets = []
    two, four = out["p20_case2"], out["p20_case4"]
    for t in TARGETS:
        three, five = out[f"p20_SR{t}_case3"], out[f"p20_SR{t}_case5"]
        d = change(three, two)
        direct = change(five, four)[2]
        gap = change(three, five)[2]
        np.testing.assert_allclose(d[2], direct + gap - change(two, four)[2], atol=1e-8)
        assert min(direct, gap) >= -1e-8
        values = [*three.mean, *two.mean, *d, direct, gap]
        targets.append([t, *[f"{v:.8f}" if abs(v) > 5e-9 else "0.00000000" for v in values]])
    write_csv(
        folder,
        "fig3_target",
        "target IEA_III China_III IEA_II China_II IEA_change China_change joint_change direct_cost noncooperation_cost",
        targets,
    )


def matlab_check(path, specs, out):
    """Pass the same experiments and reference values to the optional MATLAB check."""
    data = {}
    for spec in specs:
        y = out[spec.name]
        data[spec.name] = dict(
            policy=spec.policy,
            p=spec.p,
            elasticity=spec.elasticity,
            h1=spec.h1,
            target=[] if spec.target is None else float(spec.target),
            min_release=[] if spec.min_release is None else float(spec.min_release),
            reference=np.r_[y.cost, y.normal, y.mean, y.parts],
        )
    savemat(path, data, appendmat=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuilt", action="store_true", help="Use only freshly solved policies in rebuilt/"
    )
    parser.add_argument("--audit", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run Python without -O so all model checks are enabled.")
    folder = ROOT / ("rebuilt" if args.rebuilt else "equilibria")
    specs = list(experiments())
    assert len({s.name for s in specs}) == len(specs) == 43
    policies = {s.name for s in specs if s.reuse is None}
    assert policies == {s.policy for s in specs}
    second = alternative(next(s for s in specs if s.name == "p10_case2"))
    absent = sorted((policies | {second.name}) - {p.stem for p in folder.glob("*.mat")})
    if absent:
        raise FileNotFoundError(f"Missing policies in {folder}: {absent}")
    print(f"Verifying {len(specs)} evaluations using {len(policies)} policies...")
    out = {s.name: evaluate(s, folder) for s in specs}
    other = evaluate(second, folder)
    print("Maximum unilateral gain in USD: %.7f" % max(y.gain for y in [*out.values(), other]))
    print("Independent planner value iteration passed.")
    verify(out["p10_case2"], other, out["p10_case3"])
    if args.audit:
        matlab_check(args.audit, [*specs, second], {**out, second.name: other})
    destination = ROOT / "rebuilt" if args.rebuilt else ROOT
    for name in ["results", "figures"]:
        (destination / name).mkdir(exist_ok=True)
    report(out, destination / "results")
    from make_paper_figures import draw

    draw(destination)
    print("Tables 4–6, Section 4 comparisons and Figures 1–3 reproduced.")
    if args.rebuilt:
        for path in sorted((ROOT / "results").glob("*.csv")):
            with path.open(newline="") as f, (destination / "results" / path.name).open(newline="") as g:
                if list(csv.reader(f)) != list(csv.reader(g)):
                    raise ValueError(f"{path.name} differs from the archived output. "
                                     "Check equilibrium selection and solver logs.")
        print("Rebuilt CSV results match the reference files.")


if __name__ == "__main__":
    main()
