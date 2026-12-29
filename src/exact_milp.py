"""Exact Multi-Period MILP & Two-Stage Stochastic Solver in Pyomo + HiGHS.

Formulates the multi-echelon reverse logistics & returns re-routing problem
using Pyomo ConcreteModel and solves it via the open-source HiGHS solver
(through `highspy` / Pyomo's APPSI HiGHS interface).

Supports:
- Deterministic Mode (|S| = 1 expected scenario)
- Two-Stage Stochastic Mode (S in {3, 5, 10, ...} scenarios)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.appsi.solvers import Highs
from pyomo.core.expr.numeric_expr import LinearExpression

from src.data_generator import NetworkInstance


@dataclass
class FlowBreakdown:
    """Aggregated physical flow, revenue, cost, and sustainability metrics."""

    grade_a_local_units: float = 0.0  # Total Grade A store sales (local + transshipped)
    grade_a_transshipped_units: float = 0.0
    grade_b_to_hub_units: float = 0.0
    grade_b_refurbished_units: float = 0.0
    grade_b_to_store_units: float = 0.0
    grade_b_sold_units: float = 0.0
    grade_b_to_outlet_units: float = 0.0
    grade_c_liquidated_units: float = 0.0
    grade_c_disposed_units: float = 0.0
    total_carbon_kg: float = 0.0
    hub_utilization_pct: float = 0.0
    stage1_fixed_cost: float = 0.0
    revenue_total: float = 0.0
    transport_carbon_cost: float = 0.0
    dispatch_spot_cost: float = 0.0
    refurb_insp_cost: float = 0.0
    holding_disposal_writeoff_cost: float = 0.0
    net_profit: float = 0.0


def compute_rel_gap_pct(obj: Optional[float], bound: Optional[float]) -> Optional[float]:
    """Unified maximization optimality gap: 100 * max(0, bound - obj) / max(1e-6, abs(bound))."""
    if obj is None or bound is None or not (np.isfinite(obj) and np.isfinite(bound)):
        return None
    gap = 100.0 * max(0.0, float(bound) - float(obj)) / max(1e-6, abs(float(bound)))
    return 0.0 if abs(gap) < 1e-12 else float(gap)


def clean_zero(val: float, tol: float = 1e-9) -> float:
    """Eliminate negative-zero (-0.0) display artifacts."""
    return 0.0 if abs(val) < tol else float(val)


@dataclass
class SolverResult:
    """Unified output container for Exact MILP and Heuristic solvers."""

    solver_name: str
    status: str
    objective: Optional[float]
    best_bound: Optional[float]
    mip_gap_pct: Optional[float]
    solve_time: float
    build_time: float = 0.0
    solver_time: float = 0.0
    lp_fallback_time: float = 0.0
    bound_source: str = ""
    n_vars: int = 0
    n_binaries: int = 0
    n_constraints: int = 0
    is_feasible: bool = True
    feasibility_max_violation: float = 0.0
    breakdown: FlowBreakdown = field(default_factory=FlowBreakdown)
    stage1_z_base: Optional[np.ndarray] = None
    stage1_z_surge: Optional[np.ndarray] = None
    stage1_v_sh: Optional[Dict[Tuple[int, int, int], int]] = None
    edge_flows_ss: Dict[Tuple[int, int], float] = field(default_factory=dict)
    edge_flows_sh: Dict[Tuple[int, int], float] = field(default_factory=dict)
    edge_flows_hs: Dict[Tuple[int, int], float] = field(default_factory=dict)
    edge_flows_sl: Dict[Tuple[int, int], float] = field(default_factory=dict)
    edge_flows_hl: Dict[Tuple[int, int], float] = field(default_factory=dict)
    hub_weekly_throughput: Optional[np.ndarray] = None  # (H, T)
    period_grade_flows: List[Dict[str, float]] = field(default_factory=list)
    primal_solution: Optional[Dict[str, Any]] = None


def _lin(coefs: List[float], vars_: List[Any], constant: float = 0.0) -> Any:
    """Fast O(N) Pyomo LinearExpression helper."""
    if not vars_:
        return constant
    return LinearExpression(constant=constant, linear_coefs=coefs, linear_vars=vars_)


def estimate_milp_size(
    inst: NetworkInstance,
    tighten_big_m: bool = True,
    disaggregate_sku_bounds: bool = False,
) -> Tuple[int, int, int]:
    """Estimate (num_vars, num_binaries, num_constraints) before building Pyomo."""
    n_s = len(inst.scenarios)
    n_t = len(inst.periods)
    n_ik = sum(len(inst.store_skus[i]) for i in inst.stores)
    n_hk = sum(len(inst.hub_skus[h]) for h in inst.hubs)
    n_ss_k = sum(len(inst.active_ss_skus[e]) for e in inst.edges_ss)
    n_sh_k = sum(len(inst.store_skus[i]) for (i, _) in inst.edges_sh)
    n_hs_k = sum(len(inst.store_skus[i]) for (_, i) in inst.edges_hs)
    n_sl_k = sum(len(inst.store_skus[i]) for (i, _) in inst.edges_sl)
    n_hl_k = sum(len(inst.hub_skus[h]) for (h, _) in inst.edges_hl)

    n_arcs = (
        len(inst.edges_ss)
        + len(inst.edges_sh)
        + len(inst.edges_hs)
        + len(inst.edges_sl)
        + len(inst.edges_hl)
    )
    n_edge_k = n_ss_k + n_sh_k + n_hs_k + n_sl_k + n_hl_k
    vars_per_st = (
        n_edge_k
        + 7 * n_ik
        + 3 * n_hk
        + n_arcs
        + len(inst.edges_sh)
    )
    cons_per_st = (
        5 * n_ik
        + 2 * n_hk
        + 2 * n_arcs
        + (n_edge_k if (tighten_big_m and disaggregate_sku_bounds) else 0)
        + len(inst.edges_sh)
        + len(inst.hubs)
        + len(inst.outlets)
    )
    stage1_bins = (2 * len(inst.hubs) + len(inst.edges_sh)) * n_t
    total_bins = stage1_bins + n_arcs * n_t * n_s
    total_vars = stage1_bins + vars_per_st * n_t * n_s
    total_cons = len(inst.hubs) * n_t + cons_per_st * n_t * n_s
    return total_vars, total_bins, total_cons


def _ss_connected_components(inst: NetworkInstance) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    """Compute undirected connected components of stores over edges_ss."""
    adj: Dict[int, List[int]] = {i: [] for i in inst.stores}
    for i, j in inst.edges_ss:
        adj[i].append(j)
        adj[j].append(i)
    comp_id: Dict[int, int] = {}
    comp_nodes: Dict[int, List[int]] = {}
    cid = 0
    for s_node in inst.stores:
        if s_node in comp_id:
            continue
        queue = [s_node]
        comp_id[s_node] = cid
        nodes = []
        while queue:
            u = queue.pop()
            nodes.append(u)
            for v in adj[u]:
                if v not in comp_id:
                    comp_id[v] = cid
                    queue.append(v)
        comp_nodes[cid] = nodes
        cid += 1
    return comp_id, comp_nodes


def build_pyomo_model(
    inst: NetworkInstance,
    tighten_big_m: bool = True,
    fixed_stage1: Optional[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = None,
    disaggregate_sku_bounds: bool = False,
) -> Tuple[pyo.ConcreteModel, Dict[str, Any]]:
    """Construct the sparse multi-period MILP / Two-Stage Stochastic Pyomo model."""
    m = pyo.ConcreteModel("ReverseLogisticsMILP")

    stores = inst.stores
    hubs = inst.hubs
    outlets = inst.outlets
    periods = inst.periods
    scenarios = inst.scenarios
    last_t = periods[-1]

    # Precompute sparse index tuples
    ik_pairs = [(i, k) for i in stores for k in inst.store_skus[i]]
    hk_pairs = [(h, k) for h in hubs for k in inst.hub_skus[h]]

    ss_k_tuples = [
        (i, j, k, t, s)
        for (i, j) in inst.edges_ss
        for k in inst.active_ss_skus[(i, j)]
        for t in periods
        for s in scenarios
    ]
    sh_k_tuples = [
        (i, h, k, t, s)
        for (i, h) in inst.edges_sh
        for k in inst.store_skus[i]
        for t in periods
        for s in scenarios
    ]
    hs_k_tuples = [
        (h, i, k, t, s)
        for (h, i) in inst.edges_hs
        for k in inst.store_skus[i]
        for t in periods
        for s in scenarios
    ]
    sl_k_tuples = [
        (i, l, k, t, s)
        for (i, l) in inst.edges_sl
        for k in inst.store_skus[i]
        for t in periods
        for s in scenarios
    ]
    hl_k_tuples = [
        (h, l, k, t, s)
        for (h, l) in inst.edges_hl
        for k in inst.hub_skus[h]
        for t in periods
        for s in scenarios
    ]

    ikts_tuples = [(i, k, t, s) for (i, k) in ik_pairs for t in periods for s in scenarios]
    hkts_tuples = [(h, k, t, s) for (h, k) in hk_pairs for t in periods for s in scenarios]

    ht_tuples = [(h, t) for h in hubs for t in periods]
    sh_t_tuples = [(i, h, t) for (i, h) in inst.edges_sh for t in periods]

    ss_ts_tuples = [(i, j, t, s) for (i, j) in inst.edges_ss for t in periods for s in scenarios]
    sh_ts_tuples = [(i, h, t, s) for (i, h) in inst.edges_sh for t in periods for s in scenarios]
    hs_ts_tuples = [(h, i, t, s) for (h, i) in inst.edges_hs for t in periods for s in scenarios]
    sl_ts_tuples = [(i, l, t, s) for (i, l) in inst.edges_sl for t in periods for s in scenarios]
    hl_ts_tuples = [(h, l, t, s) for (h, l) in inst.edges_hl for t in periods for s in scenarios]

    # ---- Stage 1 Decision Variables (Here-and-Now) ----
    m.z_base = pyo.Var(ht_tuples, domain=pyo.Binary)
    m.z_surge = pyo.Var(ht_tuples, domain=pyo.Binary)
    m.v_sh = pyo.Var(sh_t_tuples, domain=pyo.Binary)

    # ---- Stage 2 Decision Variables (Recourse Flows & Dispatches) ----
    m.y_ss = pyo.Var(ss_ts_tuples, domain=pyo.Binary)
    m.y_sh = pyo.Var(sh_ts_tuples, domain=pyo.Binary)
    m.s_sh = pyo.Var(sh_ts_tuples, domain=pyo.NonNegativeReals, bounds=(0.0, 1.0))
    m.y_hs = pyo.Var(hs_ts_tuples, domain=pyo.Binary)
    m.y_sl = pyo.Var(sl_ts_tuples, domain=pyo.Binary)
    m.y_hl = pyo.Var(hl_ts_tuples, domain=pyo.Binary)

    m.x_ss = pyo.Var(ss_k_tuples, domain=pyo.NonNegativeReals)
    m.x_sh = pyo.Var(sh_k_tuples, domain=pyo.NonNegativeReals)
    m.x_hs = pyo.Var(hs_k_tuples, domain=pyo.NonNegativeReals)
    m.x_sl = pyo.Var(sl_k_tuples, domain=pyo.NonNegativeReals)
    m.x_hl = pyo.Var(hl_k_tuples, domain=pyo.NonNegativeReals)

    m.q_a = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)
    m.q_b = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)
    m.u_disp = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)

    m.I_a = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)
    m.I_b_store = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)
    m.I_b_ret = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)
    m.I_c = pyo.Var(ikts_tuples, domain=pyo.NonNegativeReals)

    m.w_ref = pyo.Var(hkts_tuples, domain=pyo.NonNegativeReals)
    m.I_b_hub = pyo.Var(hkts_tuples, domain=pyo.NonNegativeReals)
    m.I_b_fin = pyo.Var(hkts_tuples, domain=pyo.NonNegativeReals)

    # Enforce 1-week refurbishment turnaround: refurbishment started in last_t cannot finish in horizon
    if len(periods) > 0:
        for h, k in hk_pairs:
            for s in scenarios:
                m.w_ref[h, k, last_t, s].fix(0.0)
                if tighten_big_m:
                    m.I_b_fin[h, k, 0, s].fix(0.0)
        if tighten_big_m:
            for i, k in ik_pairs:
                for s in scenarios:
                    m.q_b[i, k, 0, s].fix(0.0)
                    m.I_b_ret[i, k, 0, s].fix(0.0)
            for (i, k, t, s) in ikts_tuples:
                d_ub = float(inst.demand[i, k, t, s])
                m.q_a[i, k, t, s].setub(d_ub)
                if t > 0:
                    m.q_b[i, k, t, s].setub(d_ub)

    if fixed_stage1 is not None:
        fz_base, fz_surge, fv_sh = fixed_stage1
        for h, t in ht_tuples:
            m.z_base[h, t].fix(int(round(float(fz_base[h, t]))))
            m.z_surge[h, t].fix(int(round(float(fz_surge[h, t]))))
        for i, h, t in sh_t_tuples:
            m.v_sh[i, h, t].fix(int(round(float(fv_sh.get((i, h, t), 0)))))
    elif tighten_big_m and len(periods) > 0:
        for h in hubs:
            if float(inst.hub_fixed_base[h]) > 0.0:
                m.z_base[h, last_t].fix(0.0)
                m.z_surge[h, last_t].fix(0.0)
        for (i, h) in inst.edges_sh:
            if (
                float(inst.var_cost_sh[(i, h)])
                > max(0.0, float(inst.hold_store[i]) - float(inst.hold_hub[h])) + 1e-9
                and float(inst.fixed_sh[(i, h)]) >= 0.0
                and float(inst.res_cost_sh[(i, h)]) > 0.0
            ):
                m.v_sh[i, h, last_t].fix(0.0)

    # Precompute SKU sets for fast O(1) membership inside constraint builders
    store_sku_sets = {i: set(inst.store_skus[i]) for i in stores}

    # ---- Constraints ----
    # 1. Stage 1 surge requires base line active
    m.c_surge_order = pyo.Constraint(
        ht_tuples,
        rule=lambda m, h, t: _lin([1.0, -1.0], [m.z_surge[h, t], m.z_base[h, t]]) <= 0.0,
    )

    # 2. Grade A store flow balance
    def _grade_a_bal(m, i, k, t, s):
        vars_ = [m.q_a[i, k, t, s], m.I_a[i, k, t, s]]
        coefs_ = [1.0, 1.0]
        for j in inst.out_ss[i]:
            if k in store_sku_sets[j]:
                vars_.append(m.x_ss[i, j, k, t, s])
                coefs_.append(1.0)
        for j in inst.in_ss[i]:
            if k in store_sku_sets[j]:
                vars_.append(m.x_ss[j, i, k, t, s])
                coefs_.append(-1.0)
        if t > 0:
            vars_.append(m.I_a[i, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == float(inst.returns_a[i, k, t, s])

    m.c_grade_a_bal = pyo.Constraint(ikts_tuples, rule=_grade_a_bal)

    # 3. Grade B uncollected store balance
    def _grade_b_store_bal(m, i, k, t, s):
        vars_ = [m.I_b_store[i, k, t, s]]
        coefs_ = [1.0]
        for h in inst.out_sh[i]:
            vars_.append(m.x_sh[i, h, k, t, s])
            coefs_.append(1.0)
        if t > 0:
            vars_.append(m.I_b_store[i, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == float(inst.returns_b[i, k, t, s])

    m.c_grade_b_store_bal = pyo.Constraint(ikts_tuples, rule=_grade_b_store_bal)

    # 4. Grade B hub unprocessed backlog balance
    def _grade_b_hub_bal(m, h, k, t, s):
        vars_ = [m.w_ref[h, k, t, s], m.I_b_hub[h, k, t, s]]
        coefs_ = [1.0, 1.0]
        for i in inst.in_sh[h]:
            if k in store_sku_sets[i]:
                vars_.append(m.x_sh[i, h, k, t, s])
                coefs_.append(-1.0)
        if t > 0:
            vars_.append(m.I_b_hub[h, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == 0.0

    m.c_grade_b_hub_bal = pyo.Constraint(hkts_tuples, rule=_grade_b_hub_bal)

    # 5. Hub weekly refurbishment capacity
    def _hub_cap_rule(m, h, t, s):
        sks = inst.hub_skus[h]
        vars_ = [m.w_ref[h, k, t, s] for k in sks] + [m.z_base[h, t], m.z_surge[h, t]]
        coefs_ = [1.0] * len(sks) + [-float(inst.hub_base_cap[h]), -float(inst.hub_surge_cap[h])]
        return _lin(coefs_, vars_) <= 0.0

    m.c_hub_cap = pyo.Constraint(
        [(h, t, s) for h in hubs for t in periods for s in scenarios],
        rule=_hub_cap_rule,
    )

    # 6. Grade B hub finished refurbished stock balance (1-week turnaround lag: w_ref[t-1] enters period t)
    def _grade_b_fin_bal(m, h, k, t, s):
        vars_ = [m.I_b_fin[h, k, t, s]]
        coefs_ = [1.0]
        for i in inst.out_hs[h]:
            if k in store_sku_sets[i]:
                vars_.append(m.x_hs[h, i, k, t, s])
                coefs_.append(1.0)
        for l in inst.out_hl[h]:
            vars_.append(m.x_hl[h, l, k, t, s])
            coefs_.append(1.0)
        if t > 0:
            vars_.append(m.w_ref[h, k, t - 1, s])
            coefs_.append(-1.0)
            vars_.append(m.I_b_fin[h, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == 0.0

    m.c_grade_b_fin_bal = pyo.Constraint(hkts_tuples, rule=_grade_b_fin_bal)

    # 7. Grade B store refurbished stock balance
    def _grade_b_ret_bal(m, i, k, t, s):
        vars_ = [m.q_b[i, k, t, s], m.I_b_ret[i, k, t, s]]
        coefs_ = [1.0, 1.0]
        for h in inst.in_hs[i]:
            vars_.append(m.x_hs[h, i, k, t, s])
            coefs_.append(-1.0)
        if t > 0:
            vars_.append(m.I_b_ret[i, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == 0.0

    m.c_grade_b_ret_bal = pyo.Constraint(ikts_tuples, rule=_grade_b_ret_bal)

    # 8. Addressable store demand cap (Grade A + Refurbished Grade B)
    m.c_demand_cap = pyo.Constraint(
        ikts_tuples,
        rule=lambda m, i, k, t, s: _lin([1.0, 1.0], [m.q_a[i, k, t, s], m.q_b[i, k, t, s]])
        <= float(inst.demand[i, k, t, s]),
    )

    # 9. Grade C store balance (clearance vs disposal vs carryover)
    def _grade_c_bal(m, i, k, t, s):
        vars_ = [m.u_disp[i, k, t, s], m.I_c[i, k, t, s]]
        coefs_ = [1.0, 1.0]
        for l in inst.out_sl[i]:
            vars_.append(m.x_sl[i, l, k, t, s])
            coefs_.append(1.0)
        if t > 0:
            vars_.append(m.I_c[i, k, t - 1, s])
            coefs_.append(-1.0)
        return _lin(coefs_, vars_) == float(inst.returns_c[i, k, t, s])

    m.c_grade_c_bal = pyo.Constraint(ikts_tuples, rule=_grade_c_bal)

    # 10. Liquidation outlet weekly intake capacity
    sl_by_l = {l: [i for (i, l2) in inst.edges_sl if l2 == l] for l in outlets}
    hl_by_l = {l: [h for (h, l2) in inst.edges_hl if l2 == l] for l in outlets}

    def _outlet_cap_rule(m, l, t, s):
        vars_ = []
        for i in sl_by_l[l]:
            for k in inst.store_skus[i]:
                vars_.append(m.x_sl[i, l, k, t, s])
        for h in hl_by_l[l]:
            for k in inst.hub_skus[h]:
                vars_.append(m.x_hl[h, l, k, t, s])
        if not vars_:
            return pyo.Constraint.Skip
        return _lin([1.0] * len(vars_), vars_) <= float(inst.outlet_cap[l])

    m.c_outlet_cap = pyo.Constraint(
        [(l, t, s) for l in outlets for t in periods for s in scenarios],
        rule=_outlet_cap_rule,
    )

    # Precompute 100% valid supply- and capacity-based upper bounds per (node, k, t, s)
    # (never imposes demand-side cutoffs that could exclude residual-value or batch-padding optima)
    cum_ret_a = np.cumsum(inst.returns_a, axis=2)  # (I, K, T, S)
    cum_ret_b = np.cumsum(inst.returns_b, axis=2)  # (I, K, T, S)
    cum_ret_c = np.cumsum(inst.returns_c, axis=2)  # (I, K, T, S)

    comp_id, comp_nodes = _ss_connected_components(inst)
    n_comp = len(comp_nodes)
    comp_ret_a = np.zeros((n_comp, len(inst.skus), len(periods), len(scenarios)), dtype=float)
    for cid, nodes in comp_nodes.items():
        comp_ret_a[cid] = np.sum(cum_ret_a[nodes], axis=0)

    cum_ret_b_hub = {
        h: (
            np.sum(cum_ret_b[inst.in_sh[h]], axis=0)
            if inst.in_sh[h]
            else np.zeros((len(inst.skus), len(periods), len(scenarios)), dtype=float)
        )
        for h in hubs
    }

    # Precompute per-SKU upper bounds across all 5 arc tiers when tighten_big_m=True
    u_ss_sku: Dict[Tuple[int, int, int, int, int], float] = {}
    u_sh_sku: Dict[Tuple[int, int, int, int, int], float] = {}
    u_hs_sku: Dict[Tuple[int, int, int, int, int], float] = {}
    u_sl_sku: Dict[Tuple[int, int, int, int, int], float] = {}
    u_hl_sku: Dict[Tuple[int, int, int, int, int], float] = {}

    m_ss_agg: Dict[Tuple[int, int, int, int], float] = {}
    m_sh_agg: Dict[Tuple[int, int, int, int], float] = {}
    m_hs_agg: Dict[Tuple[int, int, int, int], float] = {}
    m_sl_agg: Dict[Tuple[int, int, int, int], float] = {}
    m_hl_agg: Dict[Tuple[int, int, int, int], float] = {}

    # 11. Arc fixed-charge upper capacity, minimum batch & valid SKU upper bounds
    for (i, j) in inst.edges_ss:
        sks = inst.active_ss_skus[(i, j)]
        cap_edge = float(inst.cap_ss[(i, j)])
        has_in_i = len(inst.in_ss[i]) > 0
        for t in periods:
            for s in scenarios:
                if not tighten_big_m:
                    m_ss_agg[(i, j, t, s)] = cap_edge if sks else 0.0
                    continue
                tot_u = 0.0
                for k in sks:
                    sup = float(comp_ret_a[comp_id[i], k, t, s] if has_in_i else cum_ret_a[i, k, t, s])
                    uk = min(cap_edge, sup)
                    u_ss_sku[(i, j, k, t, s)] = uk
                    tot_u += uk
                m_ss_agg[(i, j, t, s)] = min(cap_edge, tot_u)

    def _ss_ub(m, i, j, t, s):
        sks = inst.active_ss_skus[(i, j)]
        ub = m_ss_agg[(i, j, t, s)]
        if not sks or (tighten_big_m and ub < float(inst.min_batch_ss) - 1e-9):
            m.y_ss[i, j, t, s].fix(0.0)
            for k in sks:
                m.x_ss[i, j, k, t, s].fix(0.0)
            return pyo.Constraint.Skip
        vars_ = [m.x_ss[i, j, k, t, s] for k in sks] + [m.y_ss[i, j, t, s]]
        coefs_ = [1.0] * len(sks) + [-ub]
        return _lin(coefs_, vars_) <= 0.0

    def _ss_lb(m, i, j, t, s):
        if m.y_ss[i, j, t, s].fixed:
            return pyo.Constraint.Skip
        sks = inst.active_ss_skus[(i, j)]
        vars_ = [m.x_ss[i, j, k, t, s] for k in sks] + [m.y_ss[i, j, t, s]]
        coefs_ = [1.0] * len(sks) + [-float(inst.min_batch_ss)]
        return _lin(coefs_, vars_) >= 0.0

    m.c_ss_ub = pyo.Constraint(ss_ts_tuples, rule=_ss_ub)
    m.c_ss_lb = pyo.Constraint(ss_ts_tuples, rule=_ss_lb)

    if tighten_big_m:
        for (i, j, k, t, s) in ss_k_tuples:
            vx = m.x_ss[i, j, k, t, s]
            if vx.fixed or m.y_ss[i, j, t, s].fixed:
                continue
            uk = u_ss_sku[(i, j, k, t, s)]
            if uk <= 1e-9:
                vx.fix(0.0)
            else:
                vx.setub(uk)
        if disaggregate_sku_bounds:
            def _ss_sku_ub(m, i, j, k, t, s):
                if m.y_ss[i, j, t, s].fixed or m.x_ss[i, j, k, t, s].fixed:
                    return pyo.Constraint.Skip
                uk = u_ss_sku[(i, j, k, t, s)]
                return _lin([1.0, -uk], [m.x_ss[i, j, k, t, s], m.y_ss[i, j, t, s]]) <= 0.0

            m.c_ss_sku_ub = pyo.Constraint(ss_k_tuples, rule=_ss_sku_ub)

    for (i, h) in inst.edges_sh:
        sks = inst.store_skus[i]
        cap_edge = float(inst.cap_sh[(i, h)])
        last_t_dominated = (
            float(inst.var_cost_sh[(i, h)])
            > max(0.0, float(inst.hold_store[i]) - float(inst.hold_hub[h])) + 1e-9
            and float(inst.fixed_sh[(i, h)]) >= 0.0
        )
        for t in periods:
            for s in scenarios:
                if not tighten_big_m:
                    m_sh_agg[(i, h, t, s)] = cap_edge if sks else 0.0
                    continue
                if t == last_t and last_t_dominated:
                    for k in sks:
                        u_sh_sku[(i, h, k, t, s)] = 0.0
                    m_sh_agg[(i, h, t, s)] = 0.0
                    continue
                tot_u = 0.0
                for k in sks:
                    uk = min(cap_edge, float(cum_ret_b[i, k, t, s]))
                    u_sh_sku[(i, h, k, t, s)] = uk
                    tot_u += uk
                m_sh_agg[(i, h, t, s)] = min(cap_edge, tot_u)

    def _sh_ub(m, i, h, t, s):
        sks = inst.store_skus[i]
        ub = m_sh_agg[(i, h, t, s)]
        if not sks or (tighten_big_m and ub < float(inst.min_batch_sh) - 1e-9):
            m.y_sh[i, h, t, s].fix(0.0)
            if tighten_big_m and float(inst.spot_cost_sh[(i, h)]) >= 0.0:
                m.s_sh[i, h, t, s].fix(0.0)
            for k in sks:
                m.x_sh[i, h, k, t, s].fix(0.0)
            return pyo.Constraint.Skip
        vars_ = [m.x_sh[i, h, k, t, s] for k in sks] + [m.y_sh[i, h, t, s]]
        coefs_ = [1.0] * len(sks) + [-ub]
        return _lin(coefs_, vars_) <= 0.0

    def _sh_lb(m, i, h, t, s):
        if m.y_sh[i, h, t, s].fixed:
            return pyo.Constraint.Skip
        sks = inst.store_skus[i]
        vars_ = [m.x_sh[i, h, k, t, s] for k in sks] + [m.y_sh[i, h, t, s]]
        coefs_ = [1.0] * len(sks) + [-float(inst.min_batch_sh)]
        return _lin(coefs_, vars_) >= 0.0

    def _sh_spot(m, i, h, t, s):
        if m.y_sh[i, h, t, s].fixed and float(pyo.value(m.y_sh[i, h, t, s]) or 0.0) <= 1e-9:
            return pyo.Constraint.Skip
        return _lin(
            [1.0, -1.0, 1.0], [m.s_sh[i, h, t, s], m.y_sh[i, h, t, s], m.v_sh[i, h, t]]
        ) >= 0.0

    m.c_sh_ub = pyo.Constraint(sh_ts_tuples, rule=_sh_ub)
    m.c_sh_lb = pyo.Constraint(sh_ts_tuples, rule=_sh_lb)
    m.c_sh_spot = pyo.Constraint(sh_ts_tuples, rule=_sh_spot)

    if tighten_big_m:
        for (i, h, k, t, s) in sh_k_tuples:
            vx = m.x_sh[i, h, k, t, s]
            if vx.fixed or m.y_sh[i, h, t, s].fixed:
                continue
            uk = u_sh_sku[(i, h, k, t, s)]
            if uk <= 1e-9:
                vx.fix(0.0)
            else:
                vx.setub(uk)
        if disaggregate_sku_bounds:
            def _sh_sku_ub(m, i, h, k, t, s):
                if m.y_sh[i, h, t, s].fixed or m.x_sh[i, h, k, t, s].fixed:
                    return pyo.Constraint.Skip
                uk = u_sh_sku[(i, h, k, t, s)]
                return _lin([1.0, -uk], [m.x_sh[i, h, k, t, s], m.y_sh[i, h, t, s]]) <= 0.0

            m.c_sh_sku_ub = pyo.Constraint(sh_k_tuples, rule=_sh_sku_ub)

    for (h, i) in inst.edges_hs:
        sks = inst.store_skus[i]
        cap_edge = float(inst.cap_hs[(h, i)])
        hub_max_wk = float(inst.hub_base_cap[h]) + float(inst.hub_surge_cap[h])
        for t in periods:
            hub_cum_cap = float(t) * hub_max_wk
            for s in scenarios:
                if not tighten_big_m:
                    m_hs_agg[(h, i, t, s)] = cap_edge if (sks and t > 0) else 0.0
                    continue
                if t == 0:
                    for k in sks:
                        u_hs_sku[(h, i, k, t, s)] = 0.0
                    m_hs_agg[(h, i, t, s)] = 0.0
                    continue
                tot_u = 0.0
                for k in sks:
                    uk = min(cap_edge, float(cum_ret_b_hub[h][k, t - 1, s]))
                    u_hs_sku[(h, i, k, t, s)] = uk
                    tot_u += uk
                m_hs_agg[(h, i, t, s)] = min(cap_edge, hub_cum_cap, tot_u)

    def _hs_ub(m, h, i, t, s):
        sks = inst.store_skus[i]
        ub = m_hs_agg[(h, i, t, s)]
        if not sks or (tighten_big_m and ub < float(inst.min_batch_hs) - 1e-9) or (not tighten_big_m and t == 0):
            m.y_hs[h, i, t, s].fix(0.0)
            for k in sks:
                m.x_hs[h, i, k, t, s].fix(0.0)
            return pyo.Constraint.Skip
        vars_ = [m.x_hs[h, i, k, t, s] for k in sks] + [m.y_hs[h, i, t, s]]
        coefs_ = [1.0] * len(sks) + [-ub]
        return _lin(coefs_, vars_) <= 0.0

    def _hs_lb(m, h, i, t, s):
        if m.y_hs[h, i, t, s].fixed:
            return pyo.Constraint.Skip
        sks = inst.store_skus[i]
        vars_ = [m.x_hs[h, i, k, t, s] for k in sks] + [m.y_hs[h, i, t, s]]
        coefs_ = [1.0] * len(sks) + [-float(inst.min_batch_hs)]
        return _lin(coefs_, vars_) >= 0.0

    m.c_hs_ub = pyo.Constraint(hs_ts_tuples, rule=_hs_ub)
    m.c_hs_lb = pyo.Constraint(hs_ts_tuples, rule=_hs_lb)

    if tighten_big_m:
        for (h, i, k, t, s) in hs_k_tuples:
            vx = m.x_hs[h, i, k, t, s]
            if vx.fixed or m.y_hs[h, i, t, s].fixed:
                continue
            uk = u_hs_sku[(h, i, k, t, s)]
            if uk <= 1e-9:
                vx.fix(0.0)
            else:
                vx.setub(uk)
        if disaggregate_sku_bounds:
            def _hs_sku_ub(m, h, i, k, t, s):
                if m.y_hs[h, i, t, s].fixed or m.x_hs[h, i, k, t, s].fixed:
                    return pyo.Constraint.Skip
                uk = u_hs_sku[(h, i, k, t, s)]
                return _lin([1.0, -uk], [m.x_hs[h, i, k, t, s], m.y_hs[h, i, t, s]]) <= 0.0

            m.c_hs_sku_ub = pyo.Constraint(hs_k_tuples, rule=_hs_sku_ub)

    for (i, l) in inst.edges_sl:
        sks = inst.store_skus[i]
        cap_edge = float(inst.cap_sl[(i, l)])
        out_c = float(inst.outlet_cap[l])
        for t in periods:
            for s in scenarios:
                if not tighten_big_m:
                    m_sl_agg[(i, l, t, s)] = min(cap_edge, out_c) if sks else 0.0
                    continue
                tot_u = 0.0
                for k in sks:
                    uk = min(cap_edge, out_c, float(cum_ret_c[i, k, t, s]))
                    u_sl_sku[(i, l, k, t, s)] = uk
                    tot_u += uk
                m_sl_agg[(i, l, t, s)] = min(cap_edge, out_c, tot_u)

    def _sl_ub(m, i, l, t, s):
        sks = inst.store_skus[i]
        ub = m_sl_agg[(i, l, t, s)]
        if not sks or (tighten_big_m and ub < float(inst.min_batch_sl) - 1e-9):
            m.y_sl[i, l, t, s].fix(0.0)
            for k in sks:
                m.x_sl[i, l, k, t, s].fix(0.0)
            return pyo.Constraint.Skip
        vars_ = [m.x_sl[i, l, k, t, s] for k in sks] + [m.y_sl[i, l, t, s]]
        coefs_ = [1.0] * len(sks) + [-ub]
        return _lin(coefs_, vars_) <= 0.0

    def _sl_lb(m, i, l, t, s):
        if m.y_sl[i, l, t, s].fixed:
            return pyo.Constraint.Skip
        sks = inst.store_skus[i]
        vars_ = [m.x_sl[i, l, k, t, s] for k in sks] + [m.y_sl[i, l, t, s]]
        coefs_ = [1.0] * len(sks) + [-float(inst.min_batch_sl)]
        return _lin(coefs_, vars_) >= 0.0

    m.c_sl_ub = pyo.Constraint(sl_ts_tuples, rule=_sl_ub)
    m.c_sl_lb = pyo.Constraint(sl_ts_tuples, rule=_sl_lb)

    if tighten_big_m:
        for (i, l, k, t, s) in sl_k_tuples:
            vx = m.x_sl[i, l, k, t, s]
            if vx.fixed or m.y_sl[i, l, t, s].fixed:
                continue
            uk = u_sl_sku[(i, l, k, t, s)]
            if uk <= 1e-9:
                vx.fix(0.0)
            else:
                vx.setub(uk)
        if disaggregate_sku_bounds:
            def _sl_sku_ub(m, i, l, k, t, s):
                if m.y_sl[i, l, t, s].fixed or m.x_sl[i, l, k, t, s].fixed:
                    return pyo.Constraint.Skip
                uk = u_sl_sku[(i, l, k, t, s)]
                return _lin([1.0, -uk], [m.x_sl[i, l, k, t, s], m.y_sl[i, l, t, s]]) <= 0.0

            m.c_sl_sku_ub = pyo.Constraint(sl_k_tuples, rule=_sl_sku_ub)

    for (h, l) in inst.edges_hl:
        sks = inst.hub_skus[h]
        cap_edge = float(inst.cap_hl[(h, l)])
        out_c = float(inst.outlet_cap[l])
        hub_max_wk = float(inst.hub_base_cap[h]) + float(inst.hub_surge_cap[h])
        for t in periods:
            hub_cum_cap = float(t) * hub_max_wk
            for s in scenarios:
                if not tighten_big_m:
                    m_hl_agg[(h, l, t, s)] = min(cap_edge, out_c) if (sks and t > 0) else 0.0
                    continue
                if t == 0:
                    for k in sks:
                        u_hl_sku[(h, l, k, t, s)] = 0.0
                    m_hl_agg[(h, l, t, s)] = 0.0
                    continue
                tot_u = 0.0
                for k in sks:
                    uk = min(cap_edge, out_c, float(cum_ret_b_hub[h][k, t - 1, s]))
                    u_hl_sku[(h, l, k, t, s)] = uk
                    tot_u += uk
                m_hl_agg[(h, l, t, s)] = min(cap_edge, out_c, hub_cum_cap, tot_u)

    def _hl_ub(m, h, l, t, s):
        sks = inst.hub_skus[h]
        ub = m_hl_agg[(h, l, t, s)]
        if not sks or (tighten_big_m and ub < float(inst.min_batch_hl) - 1e-9) or (not tighten_big_m and t == 0):
            m.y_hl[h, l, t, s].fix(0.0)
            for k in sks:
                m.x_hl[h, l, k, t, s].fix(0.0)
            return pyo.Constraint.Skip
        vars_ = [m.x_hl[h, l, k, t, s] for k in sks] + [m.y_hl[h, l, t, s]]
        coefs_ = [1.0] * len(sks) + [-ub]
        return _lin(coefs_, vars_) <= 0.0

    def _hl_lb(m, h, l, t, s):
        if m.y_hl[h, l, t, s].fixed:
            return pyo.Constraint.Skip
        sks = inst.hub_skus[h]
        vars_ = [m.x_hl[h, l, k, t, s] for k in sks] + [m.y_hl[h, l, t, s]]
        coefs_ = [1.0] * len(sks) + [-float(inst.min_batch_hl)]
        return _lin(coefs_, vars_) >= 0.0

    m.c_hl_ub = pyo.Constraint(hl_ts_tuples, rule=_hl_ub)
    m.c_hl_lb = pyo.Constraint(hl_ts_tuples, rule=_hl_lb)

    if tighten_big_m:
        for (h, l, k, t, s) in hl_k_tuples:
            vx = m.x_hl[h, l, k, t, s]
            if vx.fixed or m.y_hl[h, l, t, s].fixed:
                continue
            uk = u_hl_sku[(h, l, k, t, s)]
            if uk <= 1e-9:
                vx.fix(0.0)
            else:
                vx.setub(uk)
        if disaggregate_sku_bounds:
            def _hl_sku_ub(m, h, l, k, t, s):
                if m.y_hl[h, l, t, s].fixed or m.x_hl[h, l, k, t, s].fixed:
                    return pyo.Constraint.Skip
                uk = u_hl_sku[(h, l, k, t, s)]
                return _lin([1.0, -uk], [m.x_hl[h, l, k, t, s], m.y_hl[h, l, t, s]]) <= 0.0

            m.c_hl_sku_ub = pyo.Constraint(hl_k_tuples, rule=_hl_sku_ub)

    # ---- Objective Function (Single-Pass O(N) LinearExpression) ----
    obj_vars: List[Any] = []
    obj_coefs: List[float] = []
    probs = [float(inst.prob[s]) for s in scenarios]

    for h, t in ht_tuples:
        obj_vars.extend([m.z_base[h, t], m.z_surge[h, t]])
        obj_coefs.extend([-float(inst.hub_fixed_base[h]), -float(inst.hub_fixed_surge[h])])

    for i, h, t in sh_t_tuples:
        obj_vars.append(m.v_sh[i, h, t])
        obj_coefs.append(-float(inst.res_cost_sh[(i, h)]))

    for (i, k, t, s) in ikts_tuples:
        ps = probs[s]
        hs_i = float(inst.hold_store[i])
        insp_i = float(inst.insp_cost[i])
        disp_k = float(inst.disposal_cost[k])
        wo_k = float(inst.writeoff_b[k])
        res_a_k = float(inst.residual_a[k])
        res_b_k = 0.50 * res_a_k

        obj_vars.extend(
            [
                m.q_a[i, k, t, s],
                m.q_b[i, k, t, s],
                m.u_disp[i, k, t, s],
                m.I_a[i, k, t, s],
                m.I_b_store[i, k, t, s],
                m.I_b_ret[i, k, t, s],
                m.I_c[i, k, t, s],
            ]
        )
        obj_coefs.extend(
            [
                ps * (float(inst.price_a[k, t]) - insp_i),
                ps * float(inst.price_b_store[k, t]),
                -ps * disp_k,
                -ps * hs_i + (ps * res_a_k if t == last_t else 0.0),
                -ps * hs_i - (ps * wo_k if t == last_t else 0.0),
                -ps * hs_i + (ps * res_b_k if t == last_t else 0.0),
                -ps * hs_i - (ps * disp_k if t == last_t else 0.0),
            ]
        )

    for (h, k, t, s) in hkts_tuples:
        ps = probs[s]
        hh = float(inst.hold_hub[h])
        rc = float(inst.refurb_cost[h, k])
        wo_k = float(inst.writeoff_b[k])
        obj_vars.extend([m.w_ref[h, k, t, s], m.I_b_hub[h, k, t, s], m.I_b_fin[h, k, t, s]])
        obj_coefs.extend(
            [
                -ps * rc,
                -ps * hh - (ps * wo_k if t == last_t else 0.0),
                -ps * hh,
            ]
        )

    for (i, j, k, t, s) in ss_k_tuples:
        obj_vars.append(m.x_ss[i, j, k, t, s])
        obj_coefs.append(-probs[s] * float(inst.var_cost_ss[(i, j)]))

    for (i, h, k, t, s) in sh_k_tuples:
        obj_vars.append(m.x_sh[i, h, k, t, s])
        obj_coefs.append(-probs[s] * float(inst.var_cost_sh[(i, h)]))

    for (h, i, k, t, s) in hs_k_tuples:
        obj_vars.append(m.x_hs[h, i, k, t, s])
        obj_coefs.append(-probs[s] * float(inst.var_cost_hs[(h, i)]))

    for (i, l, k, t, s) in sl_k_tuples:
        net = float(inst.salvage_c[k, l, t]) - float(inst.var_cost_sl[(i, l)])
        obj_vars.append(m.x_sl[i, l, k, t, s])
        obj_coefs.append(probs[s] * net)

    for (h, l, k, t, s) in hl_k_tuples:
        net = float(inst.price_b_outlet[k, l, t]) - float(inst.var_cost_hl[(h, l)])
        obj_vars.append(m.x_hl[h, l, k, t, s])
        obj_coefs.append(probs[s] * net)

    for (i, j, t, s) in ss_ts_tuples:
        obj_vars.append(m.y_ss[i, j, t, s])
        obj_coefs.append(-probs[s] * float(inst.fixed_ss[(i, j)]))

    for (i, h, t, s) in sh_ts_tuples:
        obj_vars.extend([m.y_sh[i, h, t, s], m.s_sh[i, h, t, s]])
        obj_coefs.extend(
            [-probs[s] * float(inst.fixed_sh[(i, h)]), -probs[s] * float(inst.spot_cost_sh[(i, h)])]
        )

    for (h, i, t, s) in hs_ts_tuples:
        obj_vars.append(m.y_hs[h, i, t, s])
        obj_coefs.append(-probs[s] * float(inst.fixed_hs[(h, i)]))

    for (i, l, t, s) in sl_ts_tuples:
        obj_vars.append(m.y_sl[i, l, t, s])
        obj_coefs.append(-probs[s] * float(inst.fixed_sl[(i, l)]))

    for (h, l, t, s) in hl_ts_tuples:
        obj_vars.append(m.y_hl[h, l, t, s])
        obj_coefs.append(-probs[s] * float(inst.fixed_hl[(h, l)]))

    m.obj = pyo.Objective(expr=_lin(obj_coefs, obj_vars), sense=pyo.maximize)

    meta = {
        "ik_pairs": ik_pairs,
        "hk_pairs": hk_pairs,
        "ss_k_tuples": ss_k_tuples,
        "sh_k_tuples": sh_k_tuples,
        "hs_k_tuples": hs_k_tuples,
        "sl_k_tuples": sl_k_tuples,
        "hl_k_tuples": hl_k_tuples,
        "ikts_tuples": ikts_tuples,
        "hkts_tuples": hkts_tuples,
        "ss_ts_tuples": ss_ts_tuples,
        "sh_ts_tuples": sh_ts_tuples,
        "hs_ts_tuples": hs_ts_tuples,
        "sl_ts_tuples": sl_ts_tuples,
        "hl_ts_tuples": hl_ts_tuples,
        "ht_tuples": ht_tuples,
        "sh_t_tuples": sh_t_tuples,
    }
    return m, meta


def _extract_solution(
    inst: NetworkInstance, m: pyo.ConcreteModel, meta: Dict[str, Any], obj_val: float
) -> Tuple[
    FlowBreakdown,
    np.ndarray,
    np.ndarray,
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
    np.ndarray,
    List[Dict[str, float]],
]:
    """Extract flow breakdowns and expected arc flows from solved Pyomo model."""
    n_h = len(inst.hubs)
    n_t = len(inst.periods)
    last_t = inst.periods[-1]
    probs = inst.prob

    z_base = np.zeros((n_h, n_t), dtype=float)
    z_surge = np.zeros((n_h, n_t), dtype=float)
    v_sh: Dict[Tuple[int, int, int], int] = {}
    s1_cost = 0.0
    for h, t in meta["ht_tuples"]:
        zb = round(float(pyo.value(m.z_base[h, t]) or 0.0))
        zs = round(float(pyo.value(m.z_surge[h, t]) or 0.0))
        z_base[h, t] = zb
        z_surge[h, t] = zs
        s1_cost += zb * float(inst.hub_fixed_base[h]) + zs * float(inst.hub_fixed_surge[h])

    for i, h, t in meta["sh_t_tuples"]:
        vh = round(float(pyo.value(m.v_sh[i, h, t]) or 0.0))
        v_sh[(i, h, t)] = int(vh)
        s1_cost += vh * float(inst.res_cost_sh[(i, h)])

    bd = FlowBreakdown(stage1_fixed_cost=s1_cost, net_profit=obj_val)
    hub_tp = np.zeros((n_h, n_t), dtype=float)
    period_rows = [
        {
            "period": t + 1,
            "grade_a_local": 0.0,
            "grade_a_transshipped": 0.0,
            "grade_b_refurbished": 0.0,
            "grade_c_liquidated": 0.0,
            "grade_c_disposed": 0.0,
        }
        for t in inst.periods
    ]

    for (i, k, t, s) in meta["ikts_tuples"]:
        ps = float(probs[s])
        qa = float(pyo.value(m.q_a[i, k, t, s]) or 0.0)
        qb = float(pyo.value(m.q_b[i, k, t, s]) or 0.0)
        ud = float(pyo.value(m.u_disp[i, k, t, s]) or 0.0)
        ia = float(pyo.value(m.I_a[i, k, t, s]) or 0.0)
        ibs = float(pyo.value(m.I_b_store[i, k, t, s]) or 0.0)
        ibr = float(pyo.value(m.I_b_ret[i, k, t, s]) or 0.0)
        ic = float(pyo.value(m.I_c[i, k, t, s]) or 0.0)

        bd.grade_a_local_units += ps * qa
        bd.grade_b_sold_units += ps * qb
        bd.grade_c_disposed_units += ps * ud
        period_rows[t]["grade_a_local"] += ps * qa
        period_rows[t]["grade_c_disposed"] += ps * ud

        bd.revenue_total += ps * (qa * float(inst.price_a[k, t]) + qb * float(inst.price_b_store[k, t]))
        bd.refurb_insp_cost += ps * qa * float(inst.insp_cost[i])
        bd.holding_disposal_writeoff_cost += ps * (
            ud * float(inst.disposal_cost[k]) + float(inst.hold_store[i]) * (ia + ibs + ibr + ic)
        )
        if t == last_t:
            res_a = float(inst.residual_a[k])
            bd.revenue_total += ps * (ia * res_a + 0.50 * res_a * ibr)
            bd.holding_disposal_writeoff_cost += ps * (
                ibs * float(inst.writeoff_b[k]) + ic * float(inst.disposal_cost[k])
            )

    for (h, k, t, s) in meta["hkts_tuples"]:
        ps = float(probs[s])
        wr = float(pyo.value(m.w_ref[h, k, t, s]) or 0.0)
        ibh = float(pyo.value(m.I_b_hub[h, k, t, s]) or 0.0)
        ibf = float(pyo.value(m.I_b_fin[h, k, t, s]) or 0.0)
        bd.grade_b_refurbished_units += ps * wr
        hub_tp[h, t] += ps * wr
        period_rows[t]["grade_b_refurbished"] += ps * wr
        bd.refurb_insp_cost += ps * wr * float(inst.refurb_cost[h, k])
        bd.holding_disposal_writeoff_cost += ps * float(inst.hold_hub[h]) * (ibh + ibf)
        if t == last_t:
            bd.holding_disposal_writeoff_cost += ps * ibh * float(inst.writeoff_b[k])

    edge_ss: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_ss}
    edge_sh: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_sh}
    edge_hs: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_hs}
    edge_sl: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_sl}
    edge_hl: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_hl}

    for (i, j, k, t, s) in meta["ss_k_tuples"]:
        val = float(pyo.value(m.x_ss[i, j, k, t, s]) or 0.0)
        if val > 1e-6:
            ps = float(probs[s])
            edge_ss[(i, j)] += ps * val
            bd.grade_a_transshipped_units += ps * val
            period_rows[t]["grade_a_transshipped"] += ps * val
            bd.transport_carbon_cost += ps * val * float(inst.var_cost_ss[(i, j)])
            bd.total_carbon_kg += ps * val * float(inst.carbon_kg_ss[(i, j)])

    for (i, h, k, t, s) in meta["sh_k_tuples"]:
        val = float(pyo.value(m.x_sh[i, h, k, t, s]) or 0.0)
        if val > 1e-6:
            ps = float(probs[s])
            edge_sh[(i, h)] += ps * val
            bd.grade_b_to_hub_units += ps * val
            bd.transport_carbon_cost += ps * val * float(inst.var_cost_sh[(i, h)])
            bd.total_carbon_kg += ps * val * float(inst.carbon_kg_sh[(i, h)])

    for (h, i, k, t, s) in meta["hs_k_tuples"]:
        val = float(pyo.value(m.x_hs[h, i, k, t, s]) or 0.0)
        if val > 1e-6:
            ps = float(probs[s])
            edge_hs[(h, i)] += ps * val
            bd.grade_b_to_store_units += ps * val
            bd.transport_carbon_cost += ps * val * float(inst.var_cost_hs[(h, i)])
            bd.total_carbon_kg += ps * val * float(inst.carbon_kg_hs[(h, i)])

    for (i, l, k, t, s) in meta["sl_k_tuples"]:
        val = float(pyo.value(m.x_sl[i, l, k, t, s]) or 0.0)
        if val > 1e-6:
            ps = float(probs[s])
            edge_sl[(i, l)] += ps * val
            bd.grade_c_liquidated_units += ps * val
            period_rows[t]["grade_c_liquidated"] += ps * val
            bd.revenue_total += ps * val * float(inst.salvage_c[k, l, t])
            bd.transport_carbon_cost += ps * val * float(inst.var_cost_sl[(i, l)])
            bd.total_carbon_kg += ps * val * float(inst.carbon_kg_sl[(i, l)])

    for (h, l, k, t, s) in meta["hl_k_tuples"]:
        val = float(pyo.value(m.x_hl[h, l, k, t, s]) or 0.0)
        if val > 1e-6:
            ps = float(probs[s])
            edge_hl[(h, l)] += ps * val
            bd.grade_b_to_outlet_units += ps * val
            bd.revenue_total += ps * val * float(inst.price_b_outlet[k, l, t])
            bd.transport_carbon_cost += ps * val * float(inst.var_cost_hl[(h, l)])
            bd.total_carbon_kg += ps * val * float(inst.carbon_kg_hl[(h, l)])

    for (i, j, t, s) in meta["ss_ts_tuples"]:
        yv = round(float(pyo.value(m.y_ss[i, j, t, s]) or 0.0))
        bd.dispatch_spot_cost += float(probs[s]) * yv * float(inst.fixed_ss[(i, j)])

    for (i, h, t, s) in meta["sh_ts_tuples"]:
        yv = round(float(pyo.value(m.y_sh[i, h, t, s]) or 0.0))
        sv = float(pyo.value(m.s_sh[i, h, t, s]) or 0.0)
        bd.dispatch_spot_cost += float(probs[s]) * (
            yv * float(inst.fixed_sh[(i, h)]) + sv * float(inst.spot_cost_sh[(i, h)])
        )

    for (h, i, t, s) in meta["hs_ts_tuples"]:
        yv = round(float(pyo.value(m.y_hs[h, i, t, s]) or 0.0))
        bd.dispatch_spot_cost += float(probs[s]) * yv * float(inst.fixed_hs[(h, i)])

    for (i, l, t, s) in meta["sl_ts_tuples"]:
        yv = round(float(pyo.value(m.y_sl[i, l, t, s]) or 0.0))
        bd.dispatch_spot_cost += float(probs[s]) * yv * float(inst.fixed_sl[(i, l)])

    for (h, l, t, s) in meta["hl_ts_tuples"]:
        yv = round(float(pyo.value(m.y_hl[h, l, t, s]) or 0.0))
        bd.dispatch_spot_cost += float(probs[s]) * yv * float(inst.fixed_hl[(h, l)])

    active_cap = float(
        np.sum(
            z_base * inst.hub_base_cap[:, None] + z_surge * inst.hub_surge_cap[:, None]
        )
    )
    bd.hub_utilization_pct = 100.0 * float(np.sum(hub_tp)) / active_cap if active_cap > 0 else 0.0

    # Grade A local units includes transshipped incoming units that got sold locally at destination j;
    # keep transshipped distinct vs net store Grade A sold at origin+dest clearly reported.
    return (
        bd,
        z_base,
        z_surge,
        v_sh,
        edge_ss,
        edge_sh,
        edge_hs,
        edge_sl,
        edge_hl,
        hub_tp,
        period_rows,
    )


def load_primal_into_model(
    m: pyo.ConcreteModel, primal: Dict[str, Any], binaries_only: bool = False
) -> None:
    """Assign a primal solution dictionary onto variables of a Pyomo model."""
    comps = (
        ("z_base", "z_surge", "v_sh", "y_ss", "y_sh", "y_hs", "y_sl", "y_hl")
        if binaries_only
        else (
            "z_base",
            "z_surge",
            "v_sh",
            "y_ss",
            "y_sh",
            "s_sh",
            "y_hs",
            "y_sl",
            "y_hl",
            "x_ss",
            "x_sh",
            "x_hs",
            "x_sl",
            "x_hl",
            "q_a",
            "q_b",
            "u_disp",
            "w_ref",
            "I_a",
            "I_b_store",
            "I_b_ret",
            "I_c",
            "I_b_hub",
            "I_b_fin",
        )
    )
    for comp_name in comps:
        var_comp = getattr(m, comp_name)
        vals = primal.get(comp_name, {})
        for idx in var_comp:
            v = var_comp[idx]
            val = float(vals.get(idx, 0.0))
            if v.fixed:
                if abs(val - float(pyo.value(v) or 0.0)) > 1e-5:
                    raise ValueError(
                        f"Primal value {val} conflicts with fixed variable {comp_name}{idx}={pyo.value(v)}"
                    )
            else:
                v.set_value(val, skip_validation=True)


def _solve_lp_relaxation_bound(
    m: pyo.ConcreteModel,
    time_limit: float,
    threads: int = 0,
) -> Optional[float]:
    """Solve LP relaxation in-place without cloning `m`, restoring binary domains on exit."""
    relaxed_vars: List[Tuple[Any, Any]] = []
    for v in m.component_data_objects(pyo.Var, active=True):
        if v.is_binary() and not v.fixed:
            relaxed_vars.append((v, v.domain))
            v.domain = pyo.UnitInterval
    try:
        opt_lp = Highs()
        opt_lp.config.load_solution = False
        opt_lp.config.time_limit = float(min(15.0, max(5.0, time_limit)))
        opt_lp.highs_options["solver"] = "choose"
        if threads > 0:
            opt_lp.highs_options["threads"] = int(threads)
        res_lp = opt_lp.solve(m)
        tc_lp = res_lp.termination_condition.name
        lp_cand = (
            res_lp.best_objective_bound
            if res_lp.best_objective_bound is not None and np.isfinite(res_lp.best_objective_bound)
            else (
                res_lp.best_feasible_objective
                if tc_lp == "optimal"
                and res_lp.best_feasible_objective is not None
                and np.isfinite(res_lp.best_feasible_objective)
                else None
            )
        )
        if lp_cand is not None and np.isfinite(lp_cand):
            return float(lp_cand)
        return None
    finally:
        for v, orig_domain in relaxed_vars:
            v.domain = orig_domain


def _solve_wait_and_see_lp_bound(
    inst: NetworkInstance,
    time_limit: float,
    threads: int = 0,
    fixed_stage1: Optional[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = None,
    tighten_big_m: bool = True,
) -> Optional[float]:
    """Compute a provably valid Wait-and-See scenario-decomposed LP upper bound.

    Relaxes non-anticipativity on Stage-1 decisions and solves S independent single-scenario
    LPs of size 1/S: UB = sum_s p_s * Z_LP(s).
    """
    per_sc_limit = float(min(10.0, max(3.0, time_limit)))
    ws_bound = 0.0
    for s in inst.scenarios:
        sub = replace(
            inst,
            scenarios=[0],
            scenario_labels=[inst.scenario_labels[s]],
            prob=np.array([1.0], dtype=float),
            demand=inst.demand[:, :, :, s : s + 1],
            returns_a=inst.returns_a[:, :, :, s : s + 1],
            returns_b=inst.returns_b[:, :, :, s : s + 1],
            returns_c=inst.returns_c[:, :, :, s : s + 1],
        )
        m_sub, _ = build_pyomo_model(
            sub,
            tighten_big_m=tighten_big_m,
            fixed_stage1=fixed_stage1,
            disaggregate_sku_bounds=False,
        )
        ub_s = _solve_lp_relaxation_bound(m_sub, time_limit=per_sc_limit, threads=threads)
        if ub_s is None or not np.isfinite(ub_s):
            return None
        ws_bound += float(inst.prob[s]) * float(ub_s)
    return float(ws_bound)


def solve_exact_milp(
    inst: NetworkInstance,
    time_limit: float = 45.0,
    mip_gap: float = 0.005,
    threads: int = 0,
    lp_bound_fallback: bool = True,
    lp_max_vars: int = 260_000,
    tighten_big_m: bool = True,
    disaggregate_sku_bounds: bool = False,
    warm_start: Optional[SolverResult] = None,
    warm_start_binaries_only: bool = False,
    fixed_stage1: Optional[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = None,
) -> SolverResult:
    """Build and solve the exact Pyomo MILP using HiGHS (highspy)."""
    est_vars, est_bins, est_cons = estimate_milp_size(
        inst,
        tighten_big_m=tighten_big_m,
        disaggregate_sku_bounds=disaggregate_sku_bounds,
    )

    t0 = time.perf_counter()
    m, meta = build_pyomo_model(
        inst,
        tighten_big_m=tighten_big_m,
        fixed_stage1=fixed_stage1,
        disaggregate_sku_bounds=disaggregate_sku_bounds,
    )
    use_warmstart = False
    if warm_start is not None and warm_start.primal_solution is not None:
        try:
            load_primal_into_model(
                m, warm_start.primal_solution, binaries_only=warm_start_binaries_only
            )
            use_warmstart = True
        except ValueError:
            # Skip incompatible warm-start (e.g., when fixed_stage1 overrides Stage-1 values)
            use_warmstart = False
    t_build = time.perf_counter() - t0

    opt = Highs()
    opt.config.load_solution = False
    opt.config.time_limit = float(time_limit)
    opt.config.mip_gap = float(mip_gap)
    if use_warmstart:
        opt.config.warmstart = True
    if threads > 0:
        opt.highs_options["threads"] = int(threads)

    t1 = time.perf_counter()
    res = opt.solve(m)
    t_solve_call = time.perf_counter() - t1
    t_lp_fb = 0.0
    total_time = time.perf_counter() - t0

    tc_name = res.termination_condition.name
    best_feas = res.best_feasible_objective
    best_bnd = res.best_objective_bound

    def _run_lp_fallback() -> Tuple[Optional[float], str, float]:
        t_fb = time.perf_counter()
        n_s = len(inst.scenarios)
        if n_s > 1 and (est_vars / n_s) <= lp_max_vars:
            ws_cand = _solve_wait_and_see_lp_bound(
                inst,
                time_limit=time_limit,
                threads=threads,
                fixed_stage1=fixed_stage1,
                tighten_big_m=tighten_big_m,
            )
            if ws_cand is not None:
                return ws_cand, "ws_lp", time.perf_counter() - t_fb
        if est_vars <= lp_max_vars:
            lp_cand = _solve_lp_relaxation_bound(m, time_limit=time_limit, threads=threads)
            if lp_cand is not None:
                return lp_cand, "lp", time.perf_counter() - t_fb
        return None, "", time.perf_counter() - t_fb

    if best_feas is None:
        bnd_out: Optional[float] = (
            float(best_bnd) if (best_bnd is not None and np.isfinite(best_bnd)) else None
        )
        bound_src = "mip" if bnd_out is not None else ""
        status_str = f"no_incumbent_{tc_name}"
        if bnd_out is None and lp_bound_fallback:
            fb_cand, fb_src, t_lp_fb = _run_lp_fallback()
            if fb_cand is not None:
                bnd_out = fb_cand
                bound_src = fb_src
                status_str = f"no_incumbent_{fb_src}_bound ({tc_name})"
            total_time = time.perf_counter() - t0

        return SolverResult(
            solver_name="Exact MILP (Pyomo + HiGHS)",
            status=status_str,
            objective=None,
            best_bound=bnd_out,
            mip_gap_pct=None,
            solve_time=total_time,
            build_time=t_build,
            solver_time=t_solve_call,
            lp_fallback_time=t_lp_fb,
            bound_source=bound_src,
            n_vars=est_vars,
            n_binaries=est_bins,
            n_constraints=est_cons,
            is_feasible=False,
        )

    opt.load_vars()
    obj_val = float(best_feas)
    (
        bd,
        z_base,
        z_surge,
        v_sh,
        edge_ss,
        edge_sh,
        edge_hs,
        edge_sl,
        edge_hl,
        hub_tp,
        period_rows,
    ) = _extract_solution(inst, m, meta, obj_val)

    has_fin_bnd = best_bnd is not None and np.isfinite(best_bnd)
    bound_src = "mip" if has_fin_bnd else ""
    if not has_fin_bnd and lp_bound_fallback:
        fb_cand, fb_src, t_lp_fb = _run_lp_fallback()
        if fb_cand is not None:
            best_bnd = fb_cand
            bound_src = fb_src
            has_fin_bnd = True
        total_time = time.perf_counter() - t0

    bnd_val: Optional[float] = float(best_bnd) if has_fin_bnd else None
    gap_pct = compute_rel_gap_pct(obj_val, bnd_val)

    status = "optimal" if tc_name == "optimal" else f"time_limit_incumbent ({tc_name})"

    return SolverResult(
        solver_name="Exact MILP (Pyomo + HiGHS)",
        status=status,
        objective=obj_val,
        best_bound=bnd_val,
        mip_gap_pct=gap_pct,
        solve_time=total_time,
        build_time=t_build,
        solver_time=t_solve_call,
        lp_fallback_time=t_lp_fb,
        bound_source=bound_src,
        n_vars=est_vars,
        n_binaries=est_bins,
        n_constraints=est_cons,
        is_feasible=True,
        breakdown=bd,
        stage1_z_base=z_base,
        stage1_z_surge=z_surge,
        stage1_v_sh=v_sh,
        edge_flows_ss=edge_ss,
        edge_flows_sh=edge_sh,
        edge_flows_hs=edge_hs,
        edge_flows_sl=edge_sl,
        edge_flows_hl=edge_hl,
        hub_weekly_throughput=hub_tp,
        period_grade_flows=period_rows,
    )
