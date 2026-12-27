# Strategic oil stockpiling under institutional commitments: A dynamic game between the IEA and China

Ying Zheng, Hongtao Ren and Xiao-Bing Zhang

## Reproduce the paper

Use Python 3.12 in a clean virtual environment. From the directory containing this file, run

```sh
python -m pip install -r requirements.txt
python run_all.py
```

All calibrated inputs and equilibrium strategies are included. No external data or MATLAB installation is needed for the Python workflow. Run Python without `-O` to keep the numerical checks enabled.

The script evaluates the archived strategies, checks the equilibrium conditions and regenerates `results/` and `figures/`. It verifies 43 configurations using 30 policies for Section 4, plus one alternative equilibrium for Section 3.4, footnote 5. Across all 858 states the script checks that no player can save USD 0.01 or more by deviating unilaterally. It verifies the joint planner’s costs separately by value iteration.

| Manuscript | Files or output |
|---|---|
| Tables 2 and 3 | Parameters in `model.py` and `solve_equilibria.py` |
| Section 3.4, footnote 5 | Console comparison, also available via `python second_equilibrium.py` |
| Tables 4–6 | CSV files and LaTeX table rows in `results/table4.*` through `results/table6.*` |
| Figures 1–3 | Vector PDFs in `figures/` and corresponding CSV files in `results/` |
| Section 4.2 | `results/holding_costs.csv` |
| Section 4.3 | `results/commitment_components.csv` and `results/fig3_target.csv` |
| Section 4.4 | `results/timing.csv` |

Stocks are in million barrels. The figures show beginning-of-year stocks or long-run averages as indicated. Cases IV and V share a panel in Figures 1 and 2 after their paths are checked for equality. The target comparison in Figure 3 uses the baseline scenario.

Costs are infinite-horizon expected discounted values at the common initial state, in billions of 2025 US dollars. Negative changes indicate savings. The console comparison for footnote 5 expresses savings as positive amounts. Both low-risk Case II equilibria give normal-year stocks of 800 and 400 million barrels for the IEA and China. Holding Case III fixed, the joint savings are USD 2.18 billion and USD 2.39 billion for the reported and alternative equilibria, respectively.

## Solve the model again

For a separate numerical rebuild, run

```sh
python solve_equilibria.py --restart-low-risk
python run_all.py --rebuilt
```

The solver writes strategies and logs to `rebuilt/`. The second command verifies the rebuilt strategies, writes new tables and figures there, and compares the CSV files with those in `results/`. The original archives remain unchanged. Set the environment variable `SPR_WORKERS` to limit parallel jobs (default 4).

The restart applies only to the reported equilibrium in low-risk Case II. It takes the set of actions assigned positive probability from the archive, initializes them with equal probabilities and recomputes probabilities and values. Omitting `--restart-low-risk` attempts continuation from the parameters first and uses the restart if that attempt returns no solution. The log records any restart.

During numerical continuation, China’s smoothing parameter equals the IEA parameter divided by `kappa`. The solver uses 0.5 for baseline Case I, 0.25 for reported low-risk Case II and 1 elsewhere in Section 4. The alternative low-risk Case II uses 0.5 with a limit of 2,500 steps per continuation call and no archived initialization. Low-risk Case I uses a fixed-seed search if continuation alone does not yield a solution. All final checks use the original unsmoothed costs. Numerical libraries can affect equilibrium selection.

## Files and optional MATLAB check

`experiments()` in `model.py` defines the Section 4 configurations. Prefixes `p20`, `p10` and `he` denote the baseline, low-risk and high-elasticity scenarios. Each file in `equilibria/` contains the IEA strategy `x` and China's response probabilities `rho`. Actions index next-period stocks. The IEA stock varies fastest, followed by China's stock and the market state.

In MATLAB R2021b or later, run `run_all` or `run_all('/path/to/python')` from this directory. The MATLAB driver calls Python and then uses the routines in `Common/` to evaluate the archived strategies independently and compare costs, cost components and reserve levels for all 44 evaluations.
