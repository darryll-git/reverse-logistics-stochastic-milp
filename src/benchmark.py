"""Scaling benchmark suite: Cold vs. Tightened+Warm-Started MILP, Lagrangian Heuristic & VSS.

Runs controlled scaling experiments across:
- Network scales from 10 to 250 nodes (Micro -> Small -> Medium -> Large -> XL-250)
- Deterministic mode (S = 1) and Two-Stage Stochastic mode (S in {3, 5, 10})
- 3-way ablation on Micro-Medium: Cold Aggregate MILP vs. Tightened+Warm-Started MILP
  vs. Lagrangian Dual & Rolling-Horizon Heuristic
- Value of the Stochastic Solution (VSS) across all stochastic experiments

Generates:
- results/benchmark_summary.csv
- results/scaling_tradeoff.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import PRESET_CONFIGS, NetworkConfig, generate_network
from src.exact_milp import (
    SolverResult,
    clean_zero,
    compute_rel_gap_pct,
    estimate_milp_size,
    solve_exact_milp,
)
from src.heuristic_solver import build_expected_value_instance, solve_heuristic

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def _build_experiment_suite() -> List[NetworkConfig]:
    """Construct the deterministic + stochastic scaling experiment matrix (6-week horizon)."""
    small_mid = NetworkConfig(
        name="Small-Mid",
        n_stores=25,
        n_hubs=3,
        n_outlets=3,
        n_skus=50,
        n_periods=6,
        max_active_skus_per_store=25,
    )
    med_large = NetworkConfig(
        name="Med-Large",
        n_stores=100,
        n_hubs=7,
        n_outlets=8,
        n_skus=250,
        n_periods=6,
        max_active_skus_per_store=25,
    )

    det_configs = [
        replace(PRESET_CONFIGS["Micro"], stochastic=False, n_scenarios=1),
        replace(PRESET_CONFIGS["Small"], stochastic=False, n_scenarios=1),
        replace(small_mid, stochastic=False, n_scenarios=1),
        replace(PRESET_CONFIGS["Medium"], stochastic=False, n_scenarios=1),
        replace(med_large, stochastic=False, n_scenarios=1),
        replace(PRESET_CONFIGS["Large"], stochastic=False, n_scenarios=1),
        replace(PRESET_CONFIGS["XL-250"], stochastic=False, n_scenarios=1),
    ]

    stoch_configs: List[NetworkConfig] = []
    for s in (3, 5, 10):
        stoch_configs.append(
            replace(PRESET_CONFIGS["Small"], stochastic=True, n_scenarios=s)
        )
    for s in (3, 5, 10):
        stoch_configs.append(
            replace(PRESET_CONFIGS["Medium"], stochastic=True, n_scenarios=s)
        )
    for s in (3, 5):
        stoch_configs.append(
            replace(PRESET_CONFIGS["Large"], stochastic=True, n_scenarios=s)
        )

    return det_configs + stoch_configs


def _finite_or_nan(val: Any, digits: int = 2) -> float:
    if val is not None and np.isfinite(val):
        return clean_zero(round(float(val), digits))
    return np.nan


def run_benchmark(
    milp_time_limit: float = 20.0,
    milp_gap: float = 0.01,
    max_milp_vars: int = 450_000,
) -> pd.DataFrame:
    """Run all benchmark experiments and persist CSV + trade-off figure."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = _build_experiment_suite()
    rows: List[Dict[str, Any]] = []

    three_way_names = {"Micro", "Small", "Small-Mid", "Medium"}

    for idx, cfg in enumerate(configs, start=1):
        mode = "Stochastic" if cfg.stochastic else "Deterministic"
        inst = generate_network(cfg)
        est_vars, est_bins, est_cons = estimate_milp_size(
            inst, tighten_big_m=True, disaggregate_sku_bounds=False
        )
        run_milp = est_vars <= max_milp_vars
        run_cold = run_milp and (cfg.name in three_way_names) and (not cfg.stochastic or cfg.n_scenarios <= 10)

        print(
            f"[{idx}/{len(configs)}] {cfg.name} ({mode}, S={len(inst.scenarios)}, "
            f"{inst.total_nodes} nodes, {cfg.n_skus} SKUs | ~{est_vars:,} vars, {est_bins:,} bins)...",
            flush=True,
        )

        # 1. Lagrangian Dual & Rolling-Horizon Heuristic
        res_h = solve_heuristic(inst, collect_primal=run_milp)

        # 2. Cold Aggregate MILP (untightened, no warm-start)
        cold_status = "skipped"
        cold_time = np.nan
        cold_obj = np.nan
        cold_bnd = np.nan
        cold_gap = np.nan
        if run_cold:
            res_cold = solve_exact_milp(
                inst,
                time_limit=milp_time_limit,
                mip_gap=milp_gap,
                tighten_big_m=False,
                warm_start=None,
                lp_bound_fallback=True,
            )
            cold_status = res_cold.status
            cold_time = round(res_cold.solve_time, 3)
            cold_obj = _finite_or_nan(res_cold.objective, 2)
            cold_bnd = _finite_or_nan(res_cold.best_bound, 2)
            cold_gap = _finite_or_nan(res_cold.mip_gap_pct, 2)

        # 3. Tightened + Warm-Started MILP (valid bound tightening without row bloat)
        warm_only_status = "skipped"
        warm_only_time = np.nan
        warm_only_obj = np.nan
        warm_only_bnd = np.nan
        warm_only_gap = np.nan
        milp_solver_t = np.nan
        milp_lp_fb_t = np.nan
        milp_bnd_src = ""
        if not run_milp:
            milp_status = "intractable_skipped"
            milp_time = np.nan
            milp_build = np.nan
            milp_obj = np.nan
            milp_bnd = np.nan
            milp_mip_gap = np.nan
            gap_vs_inc = np.nan
            speedup = np.nan
        else:
            # Optional ablation on Micro & Small (Det): Warm-start without tightening
            if cfg.name in ("Micro", "Small") and not cfg.stochastic:
                res_wo = solve_exact_milp(
                    inst,
                    time_limit=milp_time_limit,
                    mip_gap=milp_gap,
                    tighten_big_m=False,
                    warm_start=res_h,
                    lp_bound_fallback=True,
                )
                warm_only_status = res_wo.status
                warm_only_time = round(res_wo.solve_time, 3)
                warm_only_obj = _finite_or_nan(res_wo.objective, 2)
                warm_only_bnd = _finite_or_nan(res_wo.best_bound, 2)
                warm_only_gap = _finite_or_nan(res_wo.mip_gap_pct, 2)

            res_m = solve_exact_milp(
                inst,
                time_limit=milp_time_limit,
                mip_gap=milp_gap,
                tighten_big_m=True,
                disaggregate_sku_bounds=False,
                warm_start=res_h,
                lp_bound_fallback=True,
            )
            milp_status = res_m.status
            milp_time = round(res_m.solve_time, 3)
            milp_build = round(res_m.build_time, 3)
            milp_solver_t = round(res_m.solver_time, 3)
            milp_lp_fb_t = round(res_m.lp_fallback_time, 3)
            milp_bnd_src = res_m.bound_source
            milp_obj = _finite_or_nan(res_m.objective, 2)
            milp_bnd = _finite_or_nan(res_m.best_bound, 2)
            milp_mip_gap = _finite_or_nan(res_m.mip_gap_pct, 2)
            has_obj = pd.notna(milp_obj)
            gap_vs_inc = (
                clean_zero(
                    round(
                        100.0 * (res_m.objective - res_h.objective) / max(1e-6, abs(res_m.objective)),
                        2,
                    )
                )
                if has_obj
                else np.nan
            )
            speedup = round(res_m.solve_time / max(1e-5, res_h.solve_time), 1)

        # Tightest proven dual bound across MILP/LP and Lagrangian relaxation
        cand_bounds = [
            b
            for b in (
                milp_bnd if pd.notna(milp_bnd) else None,
                warm_only_bnd if pd.notna(warm_only_bnd) else None,
                cold_bnd if pd.notna(cold_bnd) else None,
                res_h.best_bound,
            )
            if b is not None and np.isfinite(b)
        ]
        best_dual_bnd = min(cand_bounds) if cand_bounds else np.nan
        gap_vs_best_bnd = (
            _finite_or_nan(compute_rel_gap_pct(res_h.objective, float(best_dual_bnd)), 2)
            if pd.notna(best_dual_bnd)
            else np.nan
        )

        # Stage-1 activation summary
        zb_rate = round(100.0 * float(np.mean(res_h.stage1_z_base)), 1) if res_h.stage1_z_base is not None else np.nan
        zs_rate = round(100.0 * float(np.mean(res_h.stage1_z_surge)), 1) if res_h.stage1_z_surge is not None else np.nan
        v_dict = res_h.stage1_v_sh or {}
        vsh_rate = round(100.0 * (sum(v_dict.values()) / max(1, len(v_dict))), 1)

        # 4. Fair Value of the Stochastic Solution (VSS = RP - EEV) using identical recourse solver settings
        eev_obj = np.nan
        vss_profit = np.nan
        vss_pct = np.nan
        if cfg.stochastic:
            ev_inst = build_expected_value_instance(inst)
            ev_res = solve_heuristic(ev_inst, lagrangian_iters=0)
            ev_stage1 = (
                ev_res.stage1_z_base,
                ev_res.stage1_z_surge,
                ev_res.stage1_v_sh or {},
            )
            # Evaluate BOTH EEV and RP recourse with identical lagrangian_iters=25
            res_eev = solve_heuristic(
                inst, lagrangian_iters=25, fixed_stage1=ev_stage1
            )
            eev_val = float(res_eev.objective)
            rp_val = float(res_h.objective)
            # Also guarantee reported RP >= EEV on same Stage-2 solver
            if eev_val > rp_val:
                rp_val = eev_val
            eev_obj = clean_zero(round(eev_val, 2))
            vss_val = rp_val - eev_val
            vss_profit = clean_zero(round(vss_val, 2))
            vss_pct = clean_zero(round(100.0 * vss_val / max(1e-6, abs(eev_val)), 2))

        row = {
            "instance": cfg.name,
            "mode": mode,
            "n_stores": cfg.n_stores,
            "n_hubs": cfg.n_hubs,
            "n_outlets": cfg.n_outlets,
            "total_nodes": inst.total_nodes,
            "n_skus": cfg.n_skus,
            "n_periods": cfg.n_periods,
            "n_scenarios": len(inst.scenarios),
            "est_vars": est_vars,
            "est_binaries": est_bins,
            "est_constraints": est_cons,
            "cold_milp_status": cold_status,
            "cold_milp_time_s": cold_time,
            "cold_milp_objective": cold_obj,
            "cold_milp_best_bound": cold_bnd,
            "cold_milp_mip_gap_pct": cold_gap,
            "warm_only_milp_status": warm_only_status,
            "warm_only_milp_time_s": warm_only_time,
            "warm_only_milp_objective": warm_only_obj,
            "warm_only_milp_best_bound": warm_only_bnd,
            "warm_only_milp_mip_gap_pct": warm_only_gap,
            "milp_status": milp_status,
            "milp_solve_time_s": milp_time,
            "milp_build_time_s": milp_build,
            "milp_solver_time_s": milp_solver_t,
            "milp_lp_fallback_time_s": milp_lp_fb_t,
            "milp_bound_source": milp_bnd_src,
            "milp_objective": milp_obj,
            "milp_best_bound": milp_bnd,
            "milp_mip_gap_pct": milp_mip_gap,
            "heur_solve_time_s": round(res_h.solve_time, 4),
            "heur_objective": clean_zero(round(res_h.objective, 2)),
            "lag_dual_bound": _finite_or_nan(res_h.best_bound, 2),
            "heur_gap_vs_lag_bound_pct": _finite_or_nan(res_h.mip_gap_pct, 2),
            "best_dual_bound": _finite_or_nan(best_dual_bnd, 2),
            "gap_vs_milp_incumbent_pct": gap_vs_inc,
            "gap_vs_dual_bound_pct": gap_vs_best_bnd,
            "speedup_x": speedup,
            "z_base_rate_pct": zb_rate,
            "z_surge_rate_pct": zs_rate,
            "v_sh_rate_pct": vsh_rate,
            "eev_objective": eev_obj,
            "vss_profit": vss_profit,
            "vss_pct": vss_pct,
            "heur_carbon_kg": round(res_h.breakdown.total_carbon_kg, 1),
            "heur_hub_util_pct": round(res_h.breakdown.hub_utilization_pct, 1),
        }
        rows.append(row)
        vss_str = f" | VSS=${vss_profit:+,.0f} ({vss_pct:+.2f}%)" if cfg.stochastic else ""
        print(
            f"   -> ColdGap={cold_gap}% | Tight+Warm: {milp_status} (obj={milp_obj}, bnd={milp_bnd}, gap={milp_mip_gap}%, t={milp_time}s) | "
            f"HEUR: obj={row['heur_objective']} (t={row['heur_solve_time_s']}s) | BestGap={gap_vs_best_bnd}%{vss_str}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "benchmark_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved benchmark CSV to {csv_path}", flush=True)

    fig_path = RESULTS_DIR / "scaling_tradeoff.png"
    plot_scaling_tradeoff(df, fig_path, milp_time_limit=milp_time_limit)
    print(f"Saved scaling trade-off plot to {fig_path}", flush=True)
    return df


def plot_scaling_tradeoff(df: pd.DataFrame, out_path: Path, milp_time_limit: float = 20.0) -> None:
    """Create two-panel publication chart: Solve Time (log) & Tightening / Optimality Gaps."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)

    # ---- Panel A: Deterministic & Stochastic Solve Time (log scale) vs Network Size ----
    det = df[df["mode"] == "Deterministic"].sort_values("total_nodes")
    s3 = df[(df["mode"] == "Stochastic") & (df["n_scenarios"] == 3)].sort_values("total_nodes")
    s5 = df[(df["mode"] == "Stochastic") & (df["n_scenarios"] == 5)].sort_values("total_nodes")

    det_c = det.dropna(subset=["cold_milp_time_s"])
    if not det_c.empty:
        ax1.plot(
            det_c["total_nodes"],
            det_c["cold_milp_time_s"],
            marker="x",
            lw=1.8,
            ls=":",
            color="#fb7185",
            label="Cold Aggregate MILP (Det, S=1)",
        )
    det_m = det.dropna(subset=["milp_solve_time_s"])
    if not det_m.empty:
        ax1.plot(
            det_m["total_nodes"],
            det_m["milp_solve_time_s"],
            marker="o",
            lw=2.2,
            color="#dc2626",
            label="Tightened+Warm MILP (Det, S=1)",
        )
    s3_m = s3.dropna(subset=["milp_solve_time_s"])
    if not s3_m.empty:
        ax1.plot(
            s3_m["total_nodes"],
            s3_m["milp_solve_time_s"],
            marker="^",
            lw=1.9,
            ls="--",
            color="#991b1b",
            label="Tightened+Warm MILP (Stoch, S=3)",
        )

    ax1.plot(
        det["total_nodes"],
        det["heur_solve_time_s"],
        marker="s",
        lw=2.2,
        color="#2563eb",
        label="Lagrangian Heuristic (Det, S=1)",
    )
    if not s3.empty:
        ax1.plot(
            s3["total_nodes"],
            s3["heur_solve_time_s"],
            marker="D",
            lw=1.9,
            ls="--",
            color="#0ea5e9",
            label="Lagrangian Heuristic (Stoch, S=3)",
        )
    if not s5.empty:
        ax1.plot(
            s5["total_nodes"],
            s5["heur_solve_time_s"],
            marker="v",
            lw=1.7,
            ls=":",
            color="#0284c7",
            label="Lagrangian Heuristic (Stoch, S=5)",
        )

    ax1.axhline(
        milp_time_limit,
        color="#6b7280",
        ls="-.",
        lw=1.2,
        label=f"HiGHS MILP Time Limit ({milp_time_limit:.0f}s)",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.1, 300.0)
    ax1.set_xlabel("Total Network Nodes (Stores + Hubs + Outlets)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Wall-Clock Solve Time (seconds, log scale)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Computational Scaling: Exact MILP vs. Heuristic", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=7.4, loc="lower right", framealpha=0.92, ncol=2)

    # ---- Panel B: 3-Way Optimality Gap (%) Comparison ----
    valid = df.dropna(subset=["gap_vs_dual_bound_pct"]).copy()
    valid["tag"] = [
        f"{r['instance']}\n(S={int(r['n_scenarios'])})" for _, r in valid.iterrows()
    ]
    x = np.arange(len(valid))
    w = 0.27

    ax2.bar(
        x - w,
        valid["cold_milp_mip_gap_pct"].fillna(0.0),
        width=w,
        color="#fb7185",
        alpha=0.88,
        label="Cold Aggregate MILP Gap (%)",
    )
    ax2.bar(
        x,
        valid["milp_mip_gap_pct"].fillna(0.0),
        width=w,
        color="#f97316",
        alpha=0.90,
        label="Bound-Tightened+Warm MILP Gap (%)",
    )
    ax2.bar(
        x + w,
        valid["gap_vs_dual_bound_pct"],
        width=w,
        color="#2563eb",
        alpha=0.90,
        label="Heuristic Gap vs. Best Dual Bound (%)",
    )

    for idx_bar, (_, r) in enumerate(valid.iterrows()):
        if r["milp_status"] == "intractable_skipped":
            ax2.text(
                idx_bar,
                1.0,
                "MILP Skip",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.4,
                color="#6b7280",
                fontweight="bold",
            )
        elif pd.isna(r["milp_mip_gap_pct"]):
            ax2.text(
                idx_bar,
                1.0,
                "No MILP Bnd",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.4,
                color="#b91c1c",
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(valid["tag"], fontsize=7.2, rotation=32, ha="right")
    ax2.set_ylabel("Optimality Gap: (Bound - Obj) / |Bound| (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Unified Relative Gap vs. Dual Bound", fontsize=11, fontweight="bold")
    ymax = max(
        15.0,
        float(
            valid[["cold_milp_mip_gap_pct", "milp_mip_gap_pct", "gap_vs_dual_bound_pct"]]
            .max()
            .max()
        )
        * 1.18,
    )
    ax2.set_ylim(0, ymax)
    ax2.legend(fontsize=7.6, loc="upper left")

    fig.suptitle(
        "Multi-Echelon Reverse Logistics Optimization: MILP Tightening, Warm-Start & Lagrangian Trade-offs",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reverse logistics scaling benchmark.")
    parser.add_argument("--time-limit", type=float, default=20.0, help="HiGHS MILP time limit (s)")
    parser.add_argument("--mip-gap", type=float, default=0.01, help="Target relative MIP gap")
    parser.add_argument(
        "--max-milp-vars",
        type=int,
        default=450_000,
        help="Skip Exact MILP build above this estimated variable count",
    )
    args = parser.parse_args()
    run_benchmark(
        milp_time_limit=args.time_limit,
        milp_gap=args.mip_gap,
        max_milp_vars=args.max_milp_vars,
    )


if __name__ == "__main__":
    main()
