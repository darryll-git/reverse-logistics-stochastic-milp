# Multi-Echelon Reverse Logistics & Returns Re-Routing Engine

Optimization prototype comparing an **Exact Two-Stage Stochastic MILP** (Pyomo + HiGHS) against a **Lagrangian Dual & Rolling-Horizon Primal-Dual Heuristic** for fast-fashion retail returns across stores, regional refurbishment hubs, and liquidation outlets.

## Key Features
- **Exact MILP (`src/exact_milp.py`):** Multi-period, multi-grade (`A`/`B`/`C`) two-stage stochastic model with 1-week Grade B refurbishment turnaround lag, minimum batch sizes, trunk-lane reservations vs. spot surcharges, time-decaying outlet salvage, and carbon penalties. Uses strictly valid supply/capacity variable upper bounds (optional disaggregated rows via `disaggregate_sku_bounds=True`), warm-starting, and in-place LP-relaxation dual bound fallback.
- **Lagrangian Dual & Rolling-Horizon Heuristic (`src/heuristic_solver.py`):** Future-aware Grade A transshipment, Grade B store pre-positioning, multi-hub spillover collection, post-dispatch final-period refurbishment absorption, multi-pass Stage-1 local search, and a provably valid Lagrangian dual upper bound anchored via vectorized multiplier sweep + block-scaled subgradient ascent.
- **Synthetic Network Generator (`src/data_generator.py`):** Spatially clustered instances from 10 nodes (`Micro`) to 250 nodes / 500 SKUs (`XL-250`) with decoupled network vs. scenario RNG streams so `S = 1, 3, 5, 10` preserve identical capacities and underlying expected means.
- **Benchmark Suite (`src/benchmark.py`):** Ablation across Cold Aggregate MILP, Warm-Only MILP, Bound-Tightened + Warm-Started MILP, and Lagrangian Heuristic, plus symmetric Value of the Stochastic Solution (`VSS = RP - EEV`) and unified gap metric `100 * (UB - Obj) / |UB|`.
- **Interactive Dashboard (`app.py`):** Streamlit UI with `@st.cache_data` solver caching, spatial flow topology, multi-period disposition charts, financial/carbon breakdowns, stochastic VSS readout, and empirical scaling tab.

## Quick Start
```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.benchmark
streamlit run app.py
```

See [docs/FORMULATION.md](docs/FORMULATION.md) for the complete mathematical formulation and [CHANGELOG.md](CHANGELOG.md) for detailed release notes and before/after benchmark comparisons.

## Latest Snapshot (2026-12-24)
- **Formulation:** `3,186` – `1,008,120` MILP constraints (`-58.1%` avg vs. 2026-12-20 baseline); valid supply/capacity-only `U^{sku}` bounds; wait-and-see LP (`ws_lp`) dual bound fallback for multi-scenario instances
- **Heuristic Runtime:** `285.55s` total across all 15 presets (`15/15` faster than 2026-12-21's `942.67s`, and faster than the `302.56s` baseline; `Large S=5`: `89.34s`)
- **Dual Gaps & VSS:** `29.03%` avg Lagrangian gap (`-4.18 pp` vs. baseline), `23.45%` avg best dual gap (`-5.10 pp` vs. baseline), symmetric VSS `$173,046.93` total (`0.96%` avg across 8 stochastic presets)
- **Tests:** Last recorded run `11/11` passing (`tests/test_solvers.py`, `2026-12-21`)
