# Changelog

All notable changes to the **Multi-Echelon Reverse Logistics & Returns Re-Routing Engine** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The workspace was initialized as a Git repository on `2026-12-29`; earlier entries (`2026-12-20`–`2026-12-24`) are anchored to verified pre-Git run snapshots and benchmark outputs.

---

## [2026-12-24] — Heuristic Runtime Recovery, `ws_lp` Bound Fallback & Latest Benchmark Snapshot

> **Provenance note:** This entry is reconstructed directly from the committed `results/benchmark_summary.csv` (`2026-12-24`), `results/scaling_tradeoff.png`, and current source files (`src/exact_milp.py`); detailed prose notes for intermediate code edits between `2026-12-21` and `2026-12-24` were not logged prior to Git initialization.

### Observed Additions / Changes in Committed State
- **Wait-and-see LP bound fallback (`src/exact_milp.py`):** `_run_lp_fallback()` now checks `_solve_wait_and_see_lp_bound(...)` (`bound_source="ws_lp"`) for multi-scenario instances before falling back to the full LP relaxation (`"lp"`), resolving a valid dual bound on `Small (Sto, S=10)` (`282,529.52`, `12.39%` gap) where the previous snapshot was unresolved.
- **Heuristic & benchmark re-run (`results/benchmark_summary.csv`, `results/scaling_tradeoff.png`):** Re-generated all 15 presets and updated the scaling tradeoff figure, reversing the `2026-12-21` heuristic runtime regression across every preset (`15/15` faster) while further tightening dual gaps and raising VSS.

### Benchmark Comparison (vs. 2026-12-21 Snapshot)

#### Summary Metrics

| Metric | Prev Run (2026-12-21) | Current Run (2026-12-24) | Delta |
|---|---:|---:|---|
| **MILP constraints (15 presets)** | `3,186` – `1,008,120` | `3,186` – `1,008,120` | Unchanged |
| **MILP build time (8 solved runs)** | `27.18s` total | `21.83s` total | `-19.7%` |
| **MILP solve time (8 solved runs)** | `431.07s` total | `319.23s` total | `-25.9%` |
| **Cold MILP gap (avg, n=5)** | `20.38%` | `16.86%` | `-3.52 pp` |
| **Tight+Warm MILP gap** | `12.36%` (`n=4`) | `10.36%` `mip` (`n=5`); `10.70%` incl. `ws_lp` (`n=6`) | `-2.00 pp` (`mip`) |
| **Heuristic total runtime (15 presets)** | `942.67s` | `285.55s` (`19.04s` mean) | `-69.7%` (`15/15` faster; `0.44x` mean ratio) |
| **Heuristic gap vs. Lag bound (avg, 15)** | `29.89%` | `29.03%` | `-0.86 pp` (improved `13/15`) |
| **Gap vs. best dual bound (avg, 15)** | `25.28%` | `23.45%` | `-1.83 pp` (improved `14/15`) |
| **Symmetric VSS % (avg, 8 stoch)** | `0.75%` | `0.96%` | `+0.21 pp` |
| **Symmetric VSS $ (total, 8 stoch)** | `$100,059` | `$173,046.93` | `+72.9%` |
| **`z_surge` zero-collapse rows** | `0/15` (`28.7%` avg) | `0/15` (`22.1%` avg) | Healthy |
| **`-0.0` CSV formatting artifacts** | `0` | `0` | Clean |

> **Test suite note:** Last recorded full test run is `11/11` passing (`tests/test_solvers.py`, `91.08s`) from the `2026-12-21` entry below.

#### All 15 Presets (`results/benchmark_summary.csv`, `2026-12-24`)

| Instance | MILP Build | MILP Solve | Bound Src | Heur Time | Lag Gap | Best Dual Gap | VSS |
|---|---:|---:|---|---:|---:|---:|---:|
| Micro (Det, S=1) | `0.10s` | `20.9s` | `mip` | `0.70s` | `25.38%` | `17.48%` | — |
| Small (Det, S=1) | `0.57s` | `22.5s` | `mip` | `0.97s` | `21.01%` | `8.56%` | — |
| Small-Mid (Det, S=1) | `1.71s` | `27.3s` | `mip` | `3.30s` | `22.97%` | `14.04%` | — |
| Medium (Det, S=1) | `5.08s` | `68.4s` | `—` | `5.18s` | `23.01%` | `23.01%` | — |
| Med-Large (Det, S=1) | `6.59s` | `73.2s` | `—` | `15.56s` | `27.45%` | `27.45%` | — |
| Large (Det, S=1) | `skip` | `skip` | `—` | `27.54s` | `33.05%` | `33.05%` | — |
| XL-250 (Det, S=1) | `skip` | `skip` | `—` | `19.61s` | `32.01%` | `32.01%` | — |
| Small (Sto, S=3) | `1.70s` | `27.1s` | `mip` | `1.21s` | `27.80%` | `9.01%` | `1.39%` (`$3,472.70`) |
| Small (Sto, S=5) | `2.06s` | `26.4s` | `mip` | `2.23s` | `28.30%` | `9.25%` | `0.99%` (`$2,453.33`) |
| Small (Sto, S=10) | `4.03s` | `53.4s` | `ws_lp` | `4.38s` | `28.90%` | `12.39%` | `1.16%` (`$2,832.93`) |
| Medium (Sto, S=3) | `skip` | `skip` | `—` | `8.36s` | `28.82%` | `28.82%` | `0.88%` (`$16,170.35`) |
| Medium (Sto, S=5) | `skip` | `skip` | `—` | `17.15s` | `29.46%` | `29.46%` | `0.67%` (`$12,202.13`) |
| Medium (Sto, S=10) | `skip` | `skip` | `—` | `31.77s` | `30.46%` | `30.46%` | `0.33%` (`$5,909.82`) |
| Large (Sto, S=3) | `skip` | `skip` | `—` | `58.24s` | `38.14%` | `38.14%` | `1.05%` (`$60,730.23`) |
| Large (Sto, S=5) | `skip` | `skip` | `—` | `89.34s` | `38.65%` | `38.65%` | `1.22%` (`$69,275.44`) |

#### Scenario Monotonicity Check (`S = 1, 3, 5, 10`)
- **Small `heur_objective`:** `281,013.63 → 252,481.49 → 249,623.27 → 247,529.70` (strictly decreasing)
- **Small `lag_dual_bound`:** `355,741.65 → 349,674.16 → 348,132.37 → 348,166.83` (slight `+$34.46` tick at `S=10`)
- **Medium `heur_objective`:** `2,026,348.80 → 1,848,134.04 → 1,825,110.67 → 1,802,073.20` (strictly decreasing)
- **Medium `lag_dual_bound`:** `2,632,084.34 → 2,596,451.81 → 2,587,486.12 → 2,591,467.39` (slight `+$3,981.27` tick at `S=10`)

#### Warm-Only Ablation (`Micro` & `Small`)
- **Micro:** cold `$98,133.82` (`13.15%` gap) | warm-only `$95,500.43` (`15.48%` gap) | tight+warm `$100,636.78` (`10.94%` gap; heuristic incumbent `$93,239.73`)
- **Small:** cold `$254,994.19` (`17.03%` gap) | warm-only `$281,013.63` (`8.56%` gap) | tight+warm `$281,013.63` (`8.57%` gap)

### Remaining Limitations
- `milp_best_bound` remains unresolved on `Medium Det`, `Med-Large Det`, and the skipped large stochastic presets.
- Lagrangian dual gaps remain `21%–39%` on `Micro`–`Large` compared to `8.6%–17.5%` where HiGHS returns a MIP or `ws_lp` bound.
- `Micro` Tight+Warm MILP (`$100,636.78`) beats the heuristic incumbent (`$93,239.73`, `7.35%` gap).
- Flow/inventory variables remain continuous rather than integer garments, and `z_base` stays at `83.3%` across all presets.

---

## [2026-12-21] — Correctness, Bound Tightening, Fair Benchmarking & UI Caching

### Added
- **Warm-only MILP ablation (`src/benchmark.py`, `results/benchmark_summary.csv`):** Added `warm_only_milp_*` columns (`status`, `time_s`, `objective`, `best_bound`, `mip_gap_pct`) on `Micro` and `Small` alongside Cold Aggregate, Bound-Tightened + Warm-Started MILP, and Heuristic.
- **Unified gap & formatting helpers (`src/exact_milp.py`):** Added `compute_rel_gap_pct` (`100 * max(0, UB - Obj) / max(1e-6, |UB|)`) and `clean_zero` (eliminates `-0.0` formatting artifacts; `5 → 0` occurrences in CSV).
- **Flow metric (`src/exact_milp.py`):** Added `FlowBreakdown.grade_b_sold_units` to track total refurbished Grade B store sales.
- **Expanded test suite (`tests/test_solvers.py`):** Added 4 tests (bringing coverage from `7/7` to `11/11` passing):
  - `test_tighten_big_m_exact_equivalence_and_valid_dual_bound` (crafted low-demand residual-value case)
  - `test_heuristic_near_optimal_on_tiny_instance` (`≤ 6%` gap vs. proven MILP optimum)
  - `test_generator_scenario_mean_invariance` (`S ∈ {1, 3, 5, 10}`)
  - `test_streamlit_app_smoke` (`AppTest` smoke check)
- **Documentation (`README.md`):** Added project overview, key features, and quick-start commands.

### Fixed
- **Invalid demand-side Big-M cutoffs (`src/exact_milp.py`, `src/heuristic_solver.py`):** Removed demand-side upper bounds on `x_ss`/`x_hs` that could exclude residual-value and minimum-batch-padding optima and invalidate the Lagrangian dual bound. On the crafted `LowDem` check, the previous run lost `$341.43` of optimal profit and yielded an invalid bound (`LagUB - TrueOpt = -$144.52`); both now match exactly (`Untight = Tight = Tight+Disagg = $3,014.20`) with a valid bound (`LagUB = $3,898.60`).
- **Cross-scenario RNG coupling & non-monotonicity (`src/data_generator.py`):** Decoupled base network/store generation (`rng`) from scenario generation (`rng_scen`), normalized scenario multipliers and idiosyncratic noise to exact unit mean under `probs`, and calibrated hub/outlet capacities from the deterministic base load. Expected profits and Lagrangian dual bounds are now strictly monotonic across `S = 1, 3, 5, 10` for both `Small` and `Medium`.
- **Negative-risk linear markdown (`src/data_generator.py`):** Switched `price_a` markdown from linear `(1 - 0.03 * t)` to exponential `exp(-0.03 * t)`.
- **Heuristic `last_t - 1` ordering & reservation bugs (`src/heuristic_solver.py`):** Dispatched finished Grade B (`x_hs`/`x_hl`) before `w_ref[t]`, reserved hub finished stock only against net future store demand uncovered by Grade A returns, replaced hardcoded `$52.0` consolidation constant with exact markdown decay, coupled outlet valuation `max_l(price[k, l] - var_cost[u, l])`, and aligned `dual_out` handling with true-profit verification.
- **Asymmetric VSS calculation (`src/benchmark.py`):** Evaluated both `RP` and `EEV` with identical recourse settings (`lagrangian_iters=25`).
- **Dashboard KPI mismatch & missing VSS (`app.py`):** Lifted `Active Solution View` above the KPI row so `Hub Util & Carbon` tracks the selected solver, added `Grade B Store Sales` to the disposition table, and surfaced `VSS` in stochastic mode.
- **Incompatible warm-start guard (`src/exact_milp.py`):** Guarded warm-starts against incompatible `fixed_stage1` configurations.
- **Documentation & dependency pin (`docs/FORMULATION.md`, `requirements.txt`):** Corrected notes on `I_b_fin` vs. `I_b_hub` terminal penalties, supply/capacity-only `U^{sku}` bounds, unified gap formula, and `grade_a_local_units`; pinned `streamlit>=1.50.0` (matching `width="stretch"` usage).

### Changed
- **Compact MILP formulation (`src/exact_milp.py`):** Applied strictly valid per-SKU supply/capacity bounds as **variable upper bounds** by default instead of redundant disaggregated linking rows (optional via `disaggregate_sku_bounds=True`), cutting constraint counts by **53.5%–60.5%** (avg **-58.14%**) across all 15 benchmark presets.
- **In-place LP relaxation bound fallback (`src/exact_milp.py`):** Replaced `m.clone()` + unbounded IPM fallback with `_solve_lp_relaxation_bound`, relaxing binaries in-place with a `5–15s` cap (`solver="choose"`) and restoring domains in a `finally` block.
- **Stronger heuristic & Lagrangian dual solver (`src/heuristic_solver.py`):** Added future-aware Grade A lateral transshipment, Grade B store pre-positioning (`I_b_ret`), multi-hub Grade B spillover collection with remaining-capacity checks, multi-pass scaled Stage-1 local search (`max_shift_evals = min(18, max(8, 2 * H))`), exact `t = 0` `q_b = 0` demand dual projection, vectorized `(demand_shadow, hub_shadow)` anchor sweep, and block-scaled RMSProp subgradient updates.
- **Dashboard caching (`app.py`):** Wrapped instance generation, solver execution, and VSS calculation in `@st.cache_data` so UI interactions do not re-solve the MILP.
- **Plot consistency (`src/benchmark.py`, `results/scaling_tradeoff.png`):** Standardized Panel B to the unified relative gap formula and removed `-0.0` artifacts.

### Benchmark Comparison (vs. 2026-12-20 Pre-Fix Baseline)

> **Apples-to-apples note:** Because `data_generator.py` decoupled RNG streams and switched `price_a` markdown to exponential decay, underlying instances changed slightly between runs. Raw objective values are not directly comparable; structural metrics, dual gaps, monotonicity, validity, and timings are the primary quality indicators.

#### Summary Metrics

| Metric | Prev Run (2026-12-20) | Current Run (2026-12-21) | Delta |
|---|---:|---:|---|
| **Test suite (`tests/test_solvers.py`)** | `7/7` (`19.92s`) | `11/11` (`91.08s`) | `+4` tests |
| **LowDem optimality / bound validity** | Cut off `-$341.43`; `LagUB - Opt = -$144.52` | Exact match `$3,014.20`; `LagUB = $3,898.60` | Fixed |
| **Tiny_1 gap vs. proven MILP opt** | `11.20%` | `3.25%` (`LagGap`: `40.05% → 13.18%`) | `-7.95 pp` |
| **MILP constraints (15 presets)** | `6,846` – `2,236,560` | `3,186` – `1,008,120` | `-58.14%` avg (`-53.5%` to `-60.5%`) |
| **MILP build time (8 solved runs)** | `42.76s` total | `27.18s` total | `-36.4%` |
| **MILP solve time (8 solved runs)** | `510.66s` total | `431.07s` total | `-15.6%` |
| **Cold MILP gap (avg, n=5)** | `24.06%` | `20.38%` | `-3.68 pp` |
| **Tight+Warm MILP gap (avg, n=4)** | `12.97%` | `12.36%` | `-0.61 pp` |
| **Heuristic gap vs. Lag bound (avg, 15)** | `33.21%` | `29.89%` | `-3.32 pp` (improved `12/15`) |
| **Gap vs. best dual bound (avg, 15)** | `28.55%` | `25.28%` | `-3.27 pp` (improved `13/15`) |
| **Symmetric VSS % (avg, 8 stoch)** | `0.36%` | `0.75%` | `+0.40 pp` (improved `6/8`) |
| **Symmetric VSS $ (total, 8 stoch)** | `$71,190` | `$100,059` | `+40.6%` |
| **Heuristic total runtime (15 presets)** | `302.56s` | `942.67s` | `+211.6%` (`2.33x` mean; regression) |
| **`z_surge` zero-collapse rows** | `3/15` (`12.0%` avg) | `0/15` (`28.7%` avg) | Resolved |
| **`-0.0` CSV formatting artifacts** | `5` | `0` | Resolved |

#### Row-by-Row Highlights (`results/benchmark_summary.csv`)

| Instance | Constraints | MILP Build | MILP Solve | Heur Time | Lag Gap | Best Dual Gap | VSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Micro (Det, S=1) | `6,846 → 3,186` (`-53.5%`) | `0.27 → 0.13s` | `22.3 → 21.0s` | `1.04 → 1.37s` (`1.32x`) | `22.06 → 26.27%` (`+4.21 pp`) | `12.11 → 17.50%` (`+5.39 pp`) | — |
| Small (Det, S=1) | `19,842 → 7,842` (`-60.5%`) | `1.02 → 0.61s` | `25.9 → 23.2s` | `2.50 → 0.98s` (`0.39x`) | `19.37 → 21.49%` (`+2.12 pp`) | `10.74 → 8.57%` (`-2.17 pp`) | — |
| Small-Mid (Det, S=1) | `60,264 → 23,988` (`-60.2%`) | `3.36 → 1.98s` | `77.3 → 29.7s` | `5.09 → 4.62s` (`0.91x`) | `27.98 → 22.61%` (`-5.37 pp`) | `14.49 → 14.16%` (`-0.33 pp`) | — |
| Medium (Det, S=1) | `141,942 → 56,430` (`-60.2%`) | `10.56 → 5.87s` | `123.3 → 74.9s` | `5.67 → 10.50s` (`1.85x`) | `33.15 → 23.89%` (`-9.26 pp`) | `33.15 → 23.89%` (`-9.26 pp`) | — |
| Med-Large (Det, S=1) | `226,908 → 98,712` (`-56.5%`) | `13.02 → 7.50s` | `62.8 → 104.1s` | `7.05 → 25.81s` (`3.66x`) | `36.28 → 30.82%` (`-5.46 pp`) | `36.28 → 30.82%` (`-5.46 pp`) | — |
| Large (Det, S=1) | `447,360 → 201,672` (`-54.9%`) | skip | skip | `17.29 → 66.23s` (`3.83x`) | `40.85 → 32.78%` (`-8.07 pp`) | `40.85 → 32.78%` (`-8.07 pp`) | — |
| XL-250 (Det, S=1) | `453,240 → 207,708` (`-54.2%`) | skip | skip | `18.42 → 70.11s` (`3.81x`) | `39.35 → 32.98%` (`-6.37 pp`) | `39.35 → 32.98%` (`-6.37 pp`) | — |
| Small (Sto, S=3) | `59,502 → 23,502` (`-60.5%`) | `2.35 → 1.73s` | `58.8 → 27.2s` | `2.38 → 3.73s` (`1.57x`) | `31.38 → 28.43%` (`-2.95 pp`) | `7.97 → 9.02%` (`+1.05 pp`) | `0.64 → 1.39%` (`$1,694 → $3,473`) |
| Small (Sto, S=5) | `99,162 → 39,162` (`-60.5%`) | `3.71 → 2.04s` | `88.6 → 56.0s` | `3.55 → 3.68s` (`1.04x`) | `23.92 → 28.97%` (`+5.05 pp`) | `9.61 → 9.43%` (`-0.18 pp`) | `0.20 → 1.00%` (`$526 → $2,463`) |
| Small (Sto, S=10) | `198,312 → 78,312` (`-60.5%`) | `8.45 → 7.32s` | `51.5 → 95.1s` | `11.73 → 19.78s` (`1.69x`) | `33.87 → 29.57%` (`-4.30 pp`) | `33.87 → 29.57%` (`-4.30 pp`) | `0.16 → 1.14%` (`$405 → $2,782`) |
| Medium (Sto, S=3) | `425,766 → 169,230` (`-60.3%`) | skip | skip | `15.51 → 32.14s` (`2.07x`) | `31.23 → 29.57%` (`-1.66 pp`) | `31.23 → 29.57%` (`-1.66 pp`) | `0.41 → 0.88%` (`$8,511 → $16,170`) |
| Medium (Sto, S=5) | `709,590 → 282,030` (`-60.3%`) | skip | skip | `19.72 → 71.51s` (`3.63x`) | `35.69 → 30.39%` (`-5.30 pp`) | `35.69 → 30.39%` (`-5.30 pp`) | `0.07 → 0.42%` (`$1,474 → $7,590`) |
| Medium (Sto, S=10) | `1,419,150 → 564,030` (`-60.3%`) | skip | skip | `39.80 → 88.44s` (`2.22x`) | `36.86 → 31.25%` (`-5.61 pp`) | `36.86 → 31.25%` (`-5.61 pp`) | `0.54 → 0.03%` (`$11,528 → $581`) |
| Large (Sto, S=3) | `1,341,960 → 604,896` (`-54.9%`) | skip | skip | `66.09 → 194.67s` (`2.95x`) | `41.97 → 39.32%` (`-2.65 pp`) | `41.97 → 39.32%` (`-2.65 pp`) | `0.15 → 0.53%` (`$8,578 → $30,758`) |
| Large (Sto, S=5) | `2,236,560 → 1,008,120` (`-54.9%`) | skip | skip | `86.72 → 349.10s` (`4.03x`) | `44.12 → 39.96%` (`-4.16 pp`) | `44.12 → 39.96%` (`-4.16 pp`) | `0.69 → 0.64%` (`$38,472 → $36,241`) |

#### Scenario Monotonicity Check
- **Small `heur_objective` (`S = 1, 3, 5, 10`):** `281,014 → 252,481 → 249,633 → 247,479` (strictly decreasing)
- **Small `lag_dual_bound`:** prev `342,197 → 387,733 → 344,183 → 375,732` → current `357,928 → 352,800 → 351,470 → 351,392`
- **Medium `heur_objective`:** prev `2,162,288 → 2,107,510 → 1,984,098 → 2,164,090` → current `2,026,349 → 1,848,134 → 1,820,499 → 1,796,745`
- **Medium `lag_dual_bound`:** prev `3,234,547 → 3,064,356 → 3,085,254 → 3,427,385` → current `2,662,527 → 2,624,153 → 2,615,314 → 2,613,567`

#### Warm-Only Ablation (`Micro` & `Small`)
- **Micro:** cold `$78,592.33` (`30.46%` gap) | warm-only `$93,239.73` (`17.50%` gap) | tight+warm `$93,239.73` (`17.50%` gap)
- **Small:** cold `$254,994.19` (`17.03%` gap) | warm-only `$281,013.63` (`8.57%` gap) | tight+warm `$281,013.63` (`8.61%` gap)

### Known Regressions & Remaining Limitations
- **Heuristic runtime regression on large instances:** Future-aware tiered array packing and larger Stage-1 local search (`max_shift_evals` up to `18`) raised total heuristic time across the 15 presets from `302.56s → 942.67s` (`+211.6%`), reaching `3.66x–4.03x` on `Med-Large` through `Large (S=5)`.
- **Individual MILP runtime spikes:** Despite faster build times, `Med-Large Det` (`62.8 → 104.1s`) and `Small S=10` (`51.5 → 95.1s`) ran slower overall.
- **3 runs with wider Lagrangian gap:** `Micro` (`+4.21 pp`), `Small Det` (`+2.12 pp`), and `Small S=5` (`+5.05 pp`) — though `best_dual_bound` gap still tightened on `Small Det` (`-2.17 pp`) and `Small S=5` (`-0.18 pp`).
- **2 runs with lower VSS:** `Medium S=10` (`0.54% → 0.03%`, `$11,528 → $581`) and `Large S=5` (`0.69% → 0.64%`, `$38,472 → $36,241`).
- **HiGHS time-limit & LP-fallback scaling:** Exact MILP still hits the `20s` limit on every tested preset; `milp_best_bound` remains unresolved above `~100k–150k` variables (`Medium Det`, `Med-Large Det`, `Small S=5`, `Small S=10`).
- **Dual looseness vs. LP relaxation:** Lagrangian gaps remain `21%–40%` on `Micro`–`Large` compared to `8.6%–17.5%` where HiGHS returns an LP/MIP bound.
- **Modeling assumptions:** Flow/inventory variables are continuous rather than integer garments, and synthetic base-shift fixed costs keep `z_base` at `83.3%` across all presets. (Repo was subsequently initialized on GitHub on `2026-12-29`.)

---

## [2026-12-20] — Pre-Fix Audit Baseline

- Initial 15-preset benchmark snapshot (`results/benchmark_summary.csv`, `results/scaling_tradeoff.png`) using disaggregated Big-M rows (`6,846` – `2,236,560` constraints), coupled RNG streams across `S`, linear `price_a` markdown, `m.clone()` LP fallback, and uncached Streamlit UI.
- `7/7` tests passed in `tests/test_solvers.py` (`19.92s`), without coverage for Big-M equivalence, tiny-instance optimality gap, scenario mean invariance, or UI smoke testing.
- Audit identified the `tighten_big_m=True` demand-side cutoff bug (`LowDem` loss `$341.43`, invalid `LagUB - TrueOpt = -$144.52`), non-monotonic scenario totals, `last_t - 1` dispatch ordering issue, asymmetric VSS evaluation, and `5` `-0.0` formatting artifacts.
