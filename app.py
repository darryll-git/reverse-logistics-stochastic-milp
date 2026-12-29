"""Interactive Streamlit dashboard for the Multi-Echelon Reverse Logistics Engine.

Run via:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_generator import PRESET_CONFIGS, NetworkConfig, generate_network
from src.exact_milp import (
    SolverResult,
    clean_zero,
    compute_rel_gap_pct,
    estimate_milp_size,
    solve_exact_milp,
)
from src.heuristic_solver import build_expected_value_instance, solve_heuristic

RESULTS_DIR = Path(__file__).resolve().parent / "results"
BENCHMARK_CSV = RESULTS_DIR / "benchmark_summary.csv"
SCALING_PNG = RESULTS_DIR / "scaling_tradeoff.png"


st.set_page_config(
    page_title="Reverse Logistics & Returns Re-Routing Engine",
    page_icon="♻️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _run_cached_solve(
    cfg: NetworkConfig,
    run_milp: bool,
    milp_time_limit: float,
    milp_gap: float,
):
    """Cache generated instance, heuristic, optional Exact MILP, and stochastic VSS across UI interactions."""
    inst = generate_network(cfg)
    est_vars, est_bins, est_cons = estimate_milp_size(
        inst, tighten_big_m=True, disaggregate_sku_bounds=False
    )
    will_run_milp = run_milp and est_vars <= 550_000

    res_heur = solve_heuristic(inst, collect_primal=will_run_milp)

    res_milp: SolverResult | None = None
    if will_run_milp:
        res_milp = solve_exact_milp(
            inst,
            time_limit=float(milp_time_limit),
            mip_gap=float(milp_gap),
            tighten_big_m=True,
            disaggregate_sku_bounds=False,
            warm_start=res_heur,
        )

    vss_info = None
    if cfg.stochastic and res_heur.objective is not None:
        ev_inst = build_expected_value_instance(inst)
        ev_res = solve_heuristic(ev_inst, lagrangian_iters=0)
        ev_stage1 = (
            ev_res.stage1_z_base,
            ev_res.stage1_z_surge,
            ev_res.stage1_v_sh or {},
        )
        res_eev = solve_heuristic(inst, lagrangian_iters=25, fixed_stage1=ev_stage1)
        if res_eev.objective is not None:
            eev_val = float(res_eev.objective)
            rp_val = max(float(res_heur.objective), eev_val)
            vss_profit = clean_zero(rp_val - eev_val)
            vss_pct = clean_zero(100.0 * vss_profit / max(1e-6, abs(eev_val)))
            vss_info = (eev_val, vss_profit, vss_pct)

    return inst, est_vars, est_bins, est_cons, will_run_milp, res_heur, res_milp, vss_info


def _plot_network_flows(inst, res: SolverResult, show_ss: bool, show_sh: bool, show_sl: bool):
    """Render a clean 2D spatial flow diagram over stores, hubs, and outlets."""
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=130)
    ax.set_facecolor("#fafafa")

    # Compute node net Grade A supply/demand balance for color coding stores
    exp_a = np.sum(inst.returns_a * inst.prob[None, None, None, :], axis=(1, 2, 3))
    exp_d = np.sum(inst.demand * inst.prob[None, None, None, :], axis=(1, 2, 3))
    surplus_ratio = (exp_a - 0.55 * exp_d) / np.maximum(1.0, exp_d)

    def _draw_edges(flow_dict, coords_u, coords_v, color, label, lw_scale, alpha=0.62):
        max_f = max([v for v in flow_dict.values()] + [1.0])
        drawn = False
        for (u, v), val in flow_dict.items():
            if val <= 0.5:
                continue
            x1, y1 = coords_u[u]
            x2, y2 = coords_v[v]
            lw = 0.7 + lw_scale * (val / max_f)
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=lw,
                    alpha=alpha,
                    shrinkA=4,
                    shrinkB=5,
                    mutation_scale=9,
                ),
                zorder=2,
            )
            if not drawn:
                ax.plot([], [], color=color, lw=2.2, label=label)
                drawn = True

    if show_ss:
        _draw_edges(
            res.edge_flows_ss,
            inst.store_coords,
            inst.store_coords,
            "#2563eb",
            "Grade A: Store-to-Store (SS)",
            lw_scale=2.8,
            alpha=0.72,
        )
    if show_sh:
        _draw_edges(
            res.edge_flows_sh,
            inst.store_coords,
            inst.hub_coords,
            "#d97706",
            "Grade B: Store-to-Hub (SH)",
            lw_scale=2.8,
            alpha=0.60,
        )
        _draw_edges(
            res.edge_flows_hs,
            inst.hub_coords,
            inst.store_coords,
            "#059669",
            "Grade B Refurb: Hub-to-Store (HS)",
            lw_scale=2.5,
            alpha=0.65,
        )
    if show_sl:
        _draw_edges(
            res.edge_flows_sl,
            inst.store_coords,
            inst.outlet_coords,
            "#7c3aed",
            "Grade C: Store-to-Outlet (SL)",
            lw_scale=2.4,
            alpha=0.50,
        )
        _draw_edges(
            res.edge_flows_hl,
            inst.hub_coords,
            inst.outlet_coords,
            "#db2777",
            "Grade B Overflow: Hub-to-Outlet (HL)",
            lw_scale=2.4,
            alpha=0.60,
        )

    # Nodes
    is_surplus = surplus_ratio >= 0
    if np.any(is_surplus):
        ax.scatter(
            inst.store_coords[is_surplus, 0],
            inst.store_coords[is_surplus, 1],
            s=46,
            c="#1d4ed8",
            edgecolors="white",
            linewidth=0.8,
            zorder=4,
            label="Return-Surplus Stores",
        )
    if np.any(~is_surplus):
        ax.scatter(
            inst.store_coords[~is_surplus, 0],
            inst.store_coords[~is_surplus, 1],
            s=46,
            c="#64748b",
            edgecolors="white",
            linewidth=0.8,
            zorder=4,
            label="Demand-Deficit Stores",
        )

    ax.scatter(
        inst.hub_coords[:, 0],
        inst.hub_coords[:, 1],
        s=155,
        marker="s",
        c="#f59e0b",
        edgecolors="#111827",
        linewidth=1.1,
        zorder=5,
        label="Refurbishment Hubs (H)",
    )
    ax.scatter(
        inst.outlet_coords[:, 0],
        inst.outlet_coords[:, 1],
        s=135,
        marker="^",
        c="#8b5cf6",
        edgecolors="#111827",
        linewidth=1.0,
        zorder=5,
        label="Liquidation Outlets (L)",
    )

    if len(inst.stores) <= 55:
        for h in inst.hubs:
            ax.text(
                inst.hub_coords[h, 0] + 2.5,
                inst.hub_coords[h, 1] + 2.5,
                f"H{h}",
                fontsize=8,
                fontweight="bold",
                color="#92400e",
                zorder=6,
            )
        for l in inst.outlets:
            ax.text(
                inst.outlet_coords[l, 0] + 2.5,
                inst.outlet_coords[l, 1] + 2.5,
                f"L{l}",
                fontsize=8,
                fontweight="bold",
                color="#5b21b6",
                zorder=6,
            )

    ax.set_title(
        f"Optimal Re-Routing Topology ({inst.config.name}: {len(inst.stores)} Stores, "
        f"{len(inst.hubs)} Hubs, {len(inst.outlets)} Outlets)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Regional X Coordinate (km)", fontsize=9)
    ax.set_ylabel("Regional Y Coordinate (km)", fontsize=9)
    ax.set_xlim(-4, 204)
    ax.set_ylim(-4, 204)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92, ncol=2)
    fig.tight_layout()
    return fig


def _plot_period_flows(period_rows):
    df = pd.DataFrame(period_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    x = np.arange(len(df))
    w = 0.6
    b1 = df["grade_a_local"]
    b2 = df["grade_b_refurbished"]
    b3 = df["grade_c_liquidated"]
    b4 = df["grade_c_disposed"]

    ax.bar(x, b1, w, label="Grade A: Store Sales (Total)", color="#60a5fa")
    ax.bar(x, b2, w, bottom=b1, label="Grade B: Hub Refurbished", color="#f59e0b")
    ax.bar(x, b3, w, bottom=b1 + b2, label="Grade C: Outlet Liquidated", color="#8b5cf6")
    ax.bar(x, b4, w, bottom=b1 + b2 + b3, label="Grade C: Disposed/Recycled", color="#ef4444")
    ax.plot(
        x,
        df["grade_a_transshipped"],
        marker="o",
        lw=2.0,
        color="#1e3a8a",
        label="Grade A: Lateral Transshipped (SS)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Week {int(p)}" for p in df["period"]])
    ax.set_ylabel("Expected Units")
    ax.set_title("Multi-Period Return Disposition by Condition Grade", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper right")
    fig.tight_layout()
    return fig


def main():
    st.title("Multi-Echelon Reverse Logistics & Returns Re-Routing Engine")
    st.caption(
        "OR prototype comparing Exact Pyomo + HiGHS MILP (disaggregated Big-M + warm-start) against a "
        "Lagrangian Dual & Rolling-Horizon Heuristic over a 6-week horizon with 1-week refurbishment turnaround."
    )

    with st.sidebar:
        st.header("Network & Uncertainty Controls")
        preset_name = st.selectbox(
            "Network Scale Preset",
            options=["Micro", "Small", "Medium", "Large", "XL-250"],
            index=1,
            help="Micro (10 nodes) up to XL-250 (250 nodes, 500 SKUs).",
        )
        base_cfg = PRESET_CONFIGS[preset_name]

        stochastic = st.toggle("Two-Stage Stochastic Mode", value=False)
        n_scenarios = (
            st.select_slider("Return Scenarios (S)", options=[3, 5, 10], value=3)
            if stochastic
            else 1
        )
        volatility = st.slider(
            "Post-Promo Spike Volatility",
            min_value=0.4,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        carbon_price = st.slider(
            "Carbon Penalty ($ / kg CO2e)",
            min_value=0.0,
            max_value=2.00,
            value=0.08,
            step=0.04,
        )
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

        st.divider()
        st.subheader("Solver Settings")
        default_run_milp = preset_name in ("Micro", "Small")
        run_milp = st.checkbox(
            "Run Exact MILP Comparison (Pyomo + HiGHS)",
            value=default_run_milp,
            help="For Medium/Large stochastic instances, MILP may hit the time limit or take >30s to build.",
        )
        milp_time_limit = st.slider("MILP Time Limit (s)", 5, 60, 15, 5, disabled=not run_milp)
        milp_gap = st.slider("MILP Relative Gap (%)", 0.5, 5.0, 1.0, 0.5, disabled=not run_milp) / 100.0

    cfg: NetworkConfig = replace(
        base_cfg,
        stochastic=stochastic,
        n_scenarios=int(n_scenarios),
        return_volatility=float(volatility),
        carbon_price=float(carbon_price),
        seed=int(seed),
    )

    with st.spinner("Solving reverse logistics optimization..."):
        (
            inst,
            est_vars,
            est_bins,
            est_cons,
            will_run_milp,
            res_heur,
            res_milp,
            vss_info,
        ) = _run_cached_solve(
            cfg,
            run_milp=run_milp,
            milp_time_limit=float(milp_time_limit),
            milp_gap=float(milp_gap),
        )

    if run_milp and not will_run_milp:
        st.warning(
            f"Estimated MILP size ({est_vars:,} vars, {est_cons:,} constraints) exceeds interactive UI threshold (550k vars). "
            "Showing Heuristic & Lagrangian Dual Bound only — inspect full scaling results in the Benchmark tab."
        )

    # Lift solution selector above KPI row so every KPI & tab reflects the active solution
    ctrl_col, s1_col1, s1_col2, s1_col3 = st.columns([1.4, 1, 1, 1])
    with ctrl_col:
        view_choice = (
            st.radio(
                "Active Solution View",
                ["Heuristic", "Exact MILP"],
                index=1,
                horizontal=True,
            )
            if (res_milp and res_milp.objective is not None)
            else "Heuristic"
        )
    active_res = res_milp if view_choice == "Exact MILP" else res_heur

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Network Size",
        f"{inst.total_nodes} nodes",
        f"{len(inst.stores)}S / {len(inst.hubs)}H / {len(inst.outlets)}L | {len(inst.skus)} SKUs",
    )
    c2.metric(
        "Heuristic Net Profit",
        f"${res_heur.objective:,.0f}",
        f"{res_heur.solve_time * 1000:.0f} ms",
    )
    if res_milp and res_milp.objective is not None:
        opt_gap = clean_zero(
            100.0 * (res_milp.objective - res_heur.objective) / max(1e-6, abs(res_milp.objective))
        )
        milp_gap_lbl = (
            f"MILP gap vs bound: {res_milp.mip_gap_pct:.2f}%"
            if res_milp.mip_gap_pct is not None
            else "MILP dual bound unresolved"
        )
        c3.metric(
            "Exact MILP Profit",
            f"${res_milp.objective:,.0f}",
            f"{res_milp.solve_time:.2f}s ({res_milp.status.split()[0]})",
        )
        c4.metric(
            "Heuristic vs MILP Gap",
            f"{opt_gap:.2f}%",
            milp_gap_lbl,
        )
    else:
        c3.metric(
            "Exact MILP Status",
            "Time Limit (No Incumbent)" if (res_milp and run_milp) else ("Skipped / Limit" if run_milp else "Disabled"),
            f"~{est_vars:,} vars",
        )
        dual_cand = (
            res_milp.best_bound
            if (res_milp and res_milp.best_bound is not None and np.isfinite(res_milp.best_bound))
            else res_heur.best_bound
        )
        if dual_cand is not None and np.isfinite(dual_cand):
            bnd_gap = compute_rel_gap_pct(res_heur.objective, dual_cand) or 0.0
            bnd_src = "MILP/LP" if (res_milp and res_milp.best_bound is not None) else "Lagrangian Dual"
            c4.metric(
                f"Heur vs {bnd_src} Gap",
                f"{bnd_gap:.2f}%",
                f"Bound: ${dual_cand:,.0f}",
            )
        else:
            c4.metric("MILP Binaries", f"{est_bins:,}", f"S = {len(inst.scenarios)}")

    c5.metric(
        f"Hub Util & Carbon ({view_choice})",
        f"{active_res.breakdown.hub_utilization_pct:.1f}%",
        f"{active_res.breakdown.total_carbon_kg:,.0f} kg CO2e",
    )

    zb_rate = 100.0 * float(np.mean(active_res.stage1_z_base)) if active_res.stage1_z_base is not None else 0.0
    zs_rate = 100.0 * float(np.mean(active_res.stage1_z_surge)) if active_res.stage1_z_surge is not None else 0.0
    v_dict = active_res.stage1_v_sh or {}
    v_rate = 100.0 * (sum(v_dict.values()) / max(1, len(v_dict))) if v_dict else 0.0
    s1_col1.metric("Stage-1 Base Shifts (z_base)", f"{zb_rate:.1f}%", f"{len(inst.hubs)} hubs x {len(inst.periods)} wks")
    s1_col2.metric("Stage-1 Surge Shifts (z_surge)", f"{zs_rate:.1f}%", "Spike overtime capacity")
    if vss_info is not None:
        eev_val, vss_profit, vss_pct = vss_info
        s1_col3.metric(
            "Stochastic Value (VSS)",
            f"${vss_profit:,.0f} ({vss_pct:+.2f}%)",
            f"EEV: ${eev_val:,.0f} | v_sh: {v_rate:.1f}%",
        )
    else:
        s1_col3.metric("Stage-1 Trunk Lanes (v_sh)", f"{v_rate:.1f}%", f"{len(inst.edges_sh)} store-hub arcs")

    tab1, tab2, tab3 = st.tabs(
        ["Routing Flow Topology", "Grade Flows & Cost Economics", "Empirical Scaling Benchmark"]
    )

    with tab1:
        col_ctrl, col_viz = st.columns([1, 3])
        with col_ctrl:
            st.markdown("**Layer Controls**")
            show_ss = st.checkbox("Grade A Lateral (SS)", value=True)
            show_sh = st.checkbox("Grade B Hub Cycle (SH / HS)", value=True)
            show_sl = st.checkbox("Outlet Clearance (SL / HL)", value=True)

            bd = active_res.breakdown
            st.markdown("**Disposition Summary (Units)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        ("Grade A Store Sales (Total)", f"{bd.grade_a_local_units:,.1f}"),
                        ("Grade A Transshipped (SS)", f"{bd.grade_a_transshipped_units:,.1f}"),
                        ("Grade B Refurbished (Hub)", f"{bd.grade_b_refurbished_units:,.1f}"),
                        ("Grade B -> Store", f"{bd.grade_b_to_store_units:,.1f}"),
                        ("Grade B Store Sales", f"{bd.grade_b_sold_units:,.1f}"),
                        ("Grade B -> Outlet", f"{bd.grade_b_to_outlet_units:,.1f}"),
                        ("Grade C Liquidated", f"{bd.grade_c_liquidated_units:,.1f}"),
                        ("Grade C Disposed", f"{bd.grade_c_disposed_units:,.1f}"),
                    ],
                    columns=["Flow Metric", "Expected Units"],
                ),
                hide_index=True,
                width="stretch",
            )

        with col_viz:
            fig_net = _plot_network_flows(inst, active_res, show_ss, show_sh, show_sl)
            st.pyplot(fig_net)
            plt.close(fig_net)

    with tab2:
        left, right = st.columns(2)
        with left:
            fig_per = _plot_period_flows(active_res.period_grade_flows)
            st.pyplot(fig_per)
            plt.close(fig_per)

        with right:
            st.markdown("**Financial & Sustainability Breakdown**")
            rows = []
            for label, attr in [
                ("Gross Recovery Revenue", "revenue_total"),
                ("Stage-1 Hub Shifts & Trunk Lanes", "stage1_fixed_cost"),
                ("Reverse Transport + Carbon Penalty", "transport_carbon_cost"),
                ("Fixed Dispatch & Spot Fees", "dispatch_spot_cost"),
                ("Hub Refurbishment & Store Triage", "refurb_insp_cost"),
                ("Holding, Disposal & Write-off", "holding_disposal_writeoff_cost"),
                ("Net Recovery Profit", "net_profit"),
                ("Total Transport Carbon (kg CO2e)", "total_carbon_kg"),
            ]:
                row = {"Component": label, "Heuristic": round(float(getattr(res_heur.breakdown, attr)), 2)}
                if res_milp and res_milp.objective is not None:
                    row["Exact MILP"] = round(float(getattr(res_milp.breakdown, attr)), 2)
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if active_res.hub_weekly_throughput is not None:
            st.markdown("**Hub Weekly Refurbishment Throughput vs. Shift Activation**")
            hub_rows = []
            for h in inst.hubs:
                cap_vec = (
                    active_res.stage1_z_base[h] * inst.hub_base_cap[h]
                    + active_res.stage1_z_surge[h] * inst.hub_surge_cap[h]
                )
                for t in inst.periods:
                    hub_rows.append(
                        {
                            "Hub": f"H{h}",
                            "Week": t + 1,
                            "Base Shift": int(active_res.stage1_z_base[h, t]),
                            "Surge Shift": int(active_res.stage1_z_surge[h, t]),
                            "Capacity": float(cap_vec[t]),
                            "Refurbished Units": round(float(active_res.hub_weekly_throughput[h, t]), 1),
                        }
                    )
            st.dataframe(pd.DataFrame(hub_rows), hide_index=True, width="stretch")

    with tab3:
        st.markdown("### Empirical Scaling Results (`results/benchmark_summary.csv`)")
        if BENCHMARK_CSV.exists():
            df_bench = pd.read_csv(BENCHMARK_CSV)
            st.dataframe(df_bench, hide_index=True, width="stretch")
        else:
            st.info("Run `python -m src.benchmark` to generate `results/benchmark_summary.csv`.")

        if SCALING_PNG.exists():
            st.image(str(SCALING_PNG), caption="Exact MILP vs. Heuristic Scaling Trade-off", width="stretch")


if __name__ == "__main__":
    main()
