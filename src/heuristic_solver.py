"""Two-Stage Lagrangian Dual & Rolling-Horizon Primal-Dual Heuristic Solver.

Implements a Lagrangian relaxation + primal repair & Stage-1 local search:
1. Primal Rolling-Horizon Allocation (Stage 2):
   For each scenario and period t = 0..|T|-1, respecting the 1-week Grade B
   refurbishment turnaround lag (items refurbished in period t enter finished
   hub buffer for dispatch in t+1, with w_ref[..., last_t] = 0):
   - Re-injects Grade A locally and consolidates Grade A lateral transshipments
     (protecting source future local demand and pre-positioning excess for
     destination future deficits);
   - Sells pre-positioned Grade B at stores and dispatches finished Grade B
     (from t-1 and earlier) from hubs to stores first (comparing against exact
     hub-to-outlet salvage alternatives);
   - Allocates liquidation outlets across Grade C clearance and finished Grade B
     overflow (reserving only net future store demand uncovered by Grade A), and
     disposes unprofitable Grade C;
   - Collects Grade B returns from stores to hubs (multi-hub spillover & exact
     remaining hub capacity awareness);
   - Refurbishes Grade B within active hub base+surge shift capacities using
     post-dispatch finished buffer levels so final-period absorption is exact.
2. Stage-1 Screening & Local Search:
   Selects initial hub shift activations (z_base, z_surge) and trunk lane
   reservations (v_sh) from arc-weighted margins, then runs multi-pass local
   search over (z_base, z_surge) paired with exact closed-form v_sh updates.
3. Provably Valid Lagrangian Dual Upper Bound (Naderi et al., IJPE 2020 style):
   Dualizes flow balances, demand caps, hub capacities, outlet caps, and spot
   linking with exact dual-feasible backward dynamic-programming projection on
   scalar multipliers, leaving independent single-arc 0-1 minimum-batch knapsack
   subproblems over 100% supply/capacity-valid bounds solved to exact optimality.
   Initialized near primal-dual equilibrium and refined with block-scaled
   subgradient ascent.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np

from src.data_generator import NetworkInstance
from src.exact_milp import (
    FlowBreakdown,
    SolverResult,
    _ss_connected_components,
    compute_rel_gap_pct,
)


@dataclass
class _HeuristicCache:
    """Precomputed scenario-independent arrays & adjacency tuples reused across rollouts and duals."""

    store_sku_arr: Dict[int, np.ndarray]
    ss_sku_arr: Dict[Tuple[int, int], np.ndarray]
    hub_sku_arr: Dict[int, np.ndarray]
    sh_edge_idx: Dict[Tuple[int, int], int]
    sl_by_l: Dict[int, List[int]]
    hl_by_l: Dict[int, List[int]]
    best_hl_net: np.ndarray  # (H, K, T)
    best_sl_net: np.ndarray  # (I, K, T)
    min_hs_by_h: Dict[int, float]
    min_hs_arr: np.ndarray  # (H,)
    fut_dem_all: np.ndarray  # (I, K, T, S)
    fut_ret_a_all: np.ndarray  # (I, K, T, S)
    tot_out_cap_wk: float
    hs_in_deg: np.ndarray  # (I,)
    ss_arcs_info: List[Tuple[int, int, np.ndarray, int, float, float, float, float, float, float, float, float]]
    hs_arcs_info: List[Tuple[int, int, np.ndarray, int, float, float, float, float, float, float]]
    sl_arcs_info: List[Tuple[int, int, np.ndarray, float, float, float, float]]
    hl_arcs_info: List[Tuple[int, int, np.ndarray, float, float, float, float]]


def _build_heuristic_cache(inst: NetworkInstance) -> _HeuristicCache:
    n_i = len(inst.stores)
    n_h = len(inst.hubs)
    n_k = len(inst.skus)
    n_t = len(inst.periods)
    n_s = len(inst.scenarios)

    store_sku_arr = {i: np.array(inst.store_skus[i], dtype=int) for i in inst.stores}
    ss_sku_arr = {e: np.array(inst.active_ss_skus[e], dtype=int) for e in inst.edges_ss}
    hub_sku_arr = {h: np.array(inst.hub_skus[h], dtype=int) for h in inst.hubs}
    sh_edge_idx = {e: idx for idx, e in enumerate(inst.edges_sh)}
    sl_by_l = {l: [i for (i, l2) in inst.edges_sl if l2 == l] for l in inst.outlets}
    hl_by_l = {l: [h for (h, l2) in inst.edges_hl if l2 == l] for l in inst.outlets}

    best_hl_net = np.full((n_h, n_k, n_t), -1e9, dtype=float)
    for h in inst.hubs:
        outs_h = inst.out_hl[h]
        if outs_h:
            vc_hl = np.array([inst.var_cost_hl[(h, l)] for l in outs_h], dtype=float)
            best_hl_net[h] = np.max(inst.price_b_outlet[:, outs_h, :] - vc_hl[None, :, None], axis=1)

    best_sl_net = np.full((n_i, n_k, n_t), -1e9, dtype=float)
    for i in inst.stores:
        outs_i = inst.out_sl[i]
        if outs_i:
            vc_sl = np.array([inst.var_cost_sl[(i, l)] for l in outs_i], dtype=float)
            best_sl_net[i] = np.max(inst.salvage_c[:, outs_i, :] - vc_sl[None, :, None], axis=1)

    min_hs_by_h = {
        h: min([inst.var_cost_hs[(h, j)] for j in inst.out_hs[h]]) if inst.out_hs[h] else 2.5
        for h in inst.hubs
    }
    min_hs_arr = np.array([min_hs_by_h[h] for h in inst.hubs], dtype=float)

    fut_dem_all = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
    fut_ret_a_all = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
    if n_t > 1:
        fut_dem_all[:, :, :-1, :] = np.cumsum(inst.demand[:, :, :0:-1, :], axis=2)[:, :, ::-1, :]
        fut_ret_a_all[:, :, :-1, :] = np.cumsum(inst.returns_a[:, :, :0:-1, :], axis=2)[:, :, ::-1, :]

    tot_out_cap_wk = float(inst.outlet_cap.sum())
    hs_in_deg = np.array([max(1, len(inst.in_hs[i])) for i in inst.stores], dtype=float)

    ss_arcs_info = [
        (
            i,
            j,
            ss_sku_arr[(i, j)],
            ss_sku_arr[(i, j)].size,
            float(inst.var_cost_ss[(i, j)]),
            float(inst.fixed_ss[(i, j)]),
            float(inst.hold_store[i]),
            float(inst.hold_store[j]),
            float(inst.insp_cost[i]),
            float(inst.insp_cost[j]),
            float(inst.cap_ss[(i, j)]),
            float(inst.carbon_kg_ss[(i, j)]),
        )
        for (i, j) in inst.edges_ss
        if ss_sku_arr[(i, j)].size > 0
    ]
    hs_arcs_info = [
        (
            h,
            j,
            store_sku_arr[j],
            store_sku_arr[j].size,
            float(inst.var_cost_hs[(h, j)]),
            float(inst.fixed_hs[(h, j)]),
            float(inst.hold_hub[h]),
            float(inst.hold_store[j]),
            float(inst.cap_hs[(h, j)]),
            float(inst.carbon_kg_hs[(h, j)]),
        )
        for (h, j) in inst.edges_hs
        if store_sku_arr[j].size > 0
    ]
    sl_arcs_info = [
        (
            i,
            l,
            store_sku_arr[i],
            float(inst.var_cost_sl[(i, l)]),
            float(inst.fixed_sl[(i, l)]),
            float(inst.cap_sl[(i, l)]),
            float(inst.carbon_kg_sl[(i, l)]),
        )
        for (i, l) in inst.edges_sl
        if store_sku_arr[i].size > 0
    ]
    hl_arcs_info = [
        (
            h,
            l,
            hub_sku_arr[h],
            float(inst.var_cost_hl[(h, l)]),
            float(inst.fixed_hl[(h, l)]),
            float(inst.cap_hl[(h, l)]),
            float(inst.carbon_kg_hl[(h, l)]),
        )
        for (h, l) in inst.edges_hl
        if hub_sku_arr[h].size > 0
    ]

    return _HeuristicCache(
        store_sku_arr=store_sku_arr,
        ss_sku_arr=ss_sku_arr,
        hub_sku_arr=hub_sku_arr,
        sh_edge_idx=sh_edge_idx,
        sl_by_l=sl_by_l,
        hl_by_l=hl_by_l,
        best_hl_net=best_hl_net,
        best_sl_net=best_sl_net,
        min_hs_by_h=min_hs_by_h,
        min_hs_arr=min_hs_arr,
        fut_dem_all=fut_dem_all,
        fut_ret_a_all=fut_ret_a_all,
        tot_out_cap_wk=tot_out_cap_wk,
        hs_in_deg=hs_in_deg,
        ss_arcs_info=ss_arcs_info,
        hs_arcs_info=hs_arcs_info,
        sl_arcs_info=sl_arcs_info,
        hl_arcs_info=hl_arcs_info,
    )


def _pack_profitable_arc(
    avail: np.ndarray,
    unit_gain: np.ndarray,
    cap_limit: float,
    min_batch: float,
    fixed_cost: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Pack profitable items up to cap_limit; return (local_idxs, q_arr, ship_tot, net_gain) or None."""
    if cap_limit < min_batch - 1e-9:
        return None
    pos = (unit_gain > 0.0) & (avail > 1e-9)
    if not pos.any():
        return None
    idxs = np.flatnonzero(pos)
    a_pos = avail[idxs]
    sum_pos = float(a_pos.sum())
    if sum_pos < min_batch - 1e-9:
        return None
    g_pos = unit_gain[idxs]
    if sum_pos <= cap_limit + 1e-9:
        net_gain = float(a_pos.dot(g_pos)) - fixed_cost
        return (idxs, a_pos, sum_pos, net_gain) if net_gain > 0.0 else None

    sub_order = np.argsort(-g_pos, kind="mergesort")
    idxs = idxs[sub_order]
    a_ord = a_pos[sub_order]
    g_ord = g_pos[sub_order]
    csum = a_ord.cumsum()
    cut = int(np.searchsorted(csum, cap_limit, side="left"))
    chosen_idxs = idxs[: cut + 1]
    q_arr = a_ord[: cut + 1].copy()
    prev_sum = float(csum[cut - 1]) if cut > 0 else 0.0
    q_arr[-1] = min(float(q_arr[-1]), max(0.0, cap_limit - prev_sum))
    if q_arr[-1] <= 1e-12:
        chosen_idxs = chosen_idxs[:-1]
        q_arr = q_arr[:-1]
    ship_tot = float(q_arr.sum())
    if ship_tot < min_batch - 1e-9:
        return None
    net_gain = float(q_arr.dot(g_ord[: q_arr.size])) - fixed_cost
    return (chosen_idxs, q_arr, ship_tot, net_gain) if net_gain > 0.0 else None


def _rollout_scenario(
    inst: NetworkInstance,
    s: int,
    z_base: np.ndarray,
    z_surge: np.ndarray,
    v_sh: Dict[Tuple[int, int, int], int],
    dual_hub: Optional[np.ndarray] = None,
    dual_out: Optional[np.ndarray] = None,
    collect_details: bool = False,
    collect_primal: bool = False,
    cache: Optional[_HeuristicCache] = None,
) -> Dict[str, Any]:
    """Execute rolling-horizon period-by-period feasible allocation for scenario s."""
    if cache is None:
        cache = _build_heuristic_cache(inst)

    n_i = len(inst.stores)
    n_h = len(inst.hubs)
    n_l = len(inst.outlets)
    n_k = len(inst.skus)
    n_t = len(inst.periods)
    last_t = n_t - 1

    if dual_hub is None:
        dual_hub = np.zeros((n_h, n_t), dtype=float)
    if dual_out is None:
        dual_out = np.zeros((n_l, n_t), dtype=float)

    # State inventories carried across periods
    I_a = np.zeros((n_i, n_k), dtype=float)
    I_b_store = np.zeros((n_i, n_k), dtype=float)
    I_b_ret = np.zeros((n_i, n_k), dtype=float)
    I_c = np.zeros((n_i, n_k), dtype=float)
    I_b_hub = np.zeros((n_h, n_k), dtype=float)
    I_b_fin = np.zeros((n_h, n_k), dtype=float)

    # Accumulators
    rev = 0.0
    tc_cost = 0.0
    disp_spot_cost = 0.0
    ref_insp_cost = 0.0
    hold_disp_wo_cost = 0.0
    carbon_kg = 0.0

    qa_tot = 0.0
    qb_tot = 0.0
    xss_tot = 0.0
    xsh_tot = 0.0
    wref_tot = 0.0
    xhs_tot = 0.0
    xhl_tot = 0.0
    xsl_tot = 0.0
    udisp_tot = 0.0

    hub_load_deficit = np.zeros((n_h, n_t), dtype=float)
    out_load_deficit = np.zeros((n_l, n_t), dtype=float)
    hub_tp = np.zeros((n_h, n_t), dtype=float)
    y_sh_active = np.zeros((len(inst.edges_sh), n_t), dtype=float)

    period_rows = [
        {
            "period": t + 1,
            "grade_a_local": 0.0,
            "grade_a_transshipped": 0.0,
            "grade_b_refurbished": 0.0,
            "grade_c_liquidated": 0.0,
            "grade_c_disposed": 0.0,
        }
        for t in range(n_t)
    ]

    edge_ss_vol: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_ss} if collect_details else {}
    edge_sh_vol: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_sh} if collect_details else {}
    edge_hs_vol: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_hs} if collect_details else {}
    edge_sl_vol: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_sl} if collect_details else {}
    edge_hl_vol: Dict[Tuple[int, int], float] = {e: 0.0 for e in inst.edges_hl} if collect_details else {}

    primal_sc: Optional[Dict[str, Any]] = None
    if collect_primal:
        primal_sc = {
            "y_ss": {},
            "y_sh": {},
            "s_sh": {},
            "y_hs": {},
            "y_sl": {},
            "y_hl": {},
            "x_ss": {},
            "x_sh": {},
            "x_hs": {},
            "x_sl": {},
            "x_hl": {},
            "q_a": np.zeros((n_i, n_k, n_t), dtype=float),
            "q_b": np.zeros((n_i, n_k, n_t), dtype=float),
            "u_disp": np.zeros((n_i, n_k, n_t), dtype=float),
            "w_ref": np.zeros((n_h, n_k, n_t), dtype=float),
            "I_a": np.zeros((n_i, n_k, n_t), dtype=float),
            "I_b_store": np.zeros((n_i, n_k, n_t), dtype=float),
            "I_b_ret": np.zeros((n_i, n_k, n_t), dtype=float),
            "I_c": np.zeros((n_i, n_k, n_t), dtype=float),
            "I_b_hub": np.zeros((n_h, n_k, n_t), dtype=float),
            "I_b_fin": np.zeros((n_h, n_k, n_t), dtype=float),
        }

    store_sku_arr = cache.store_sku_arr
    hub_sku_arr = cache.hub_sku_arr
    sh_edge_idx = cache.sh_edge_idx
    sl_by_l = cache.sl_by_l
    hl_by_l = cache.hl_by_l
    best_hl_net = cache.best_hl_net
    best_sl_net = cache.best_sl_net
    min_hs_by_h = cache.min_hs_by_h
    tot_out_cap_wk = cache.tot_out_cap_wk
    hs_in_deg = cache.hs_in_deg
    ss_arcs_info = cache.ss_arcs_info
    hs_arcs_info = cache.hs_arcs_info
    sl_arcs_info = cache.sl_arcs_info
    hl_arcs_info = cache.hl_arcs_info

    dem_s = inst.demand[:, :, :, s]  # (I, K, T)
    ret_a_s = inst.returns_a[:, :, :, s]  # (I, K, T)
    fut_dem_s = cache.fut_dem_all[:, :, :, s]  # (I, K, T)
    fut_ret_a_s = cache.fut_ret_a_all[:, :, :, s]  # (I, K, T)

    hub_cap_all = z_base * inst.hub_base_cap[:, None] + z_surge * inst.hub_surge_cap[:, None]
    min_b_ss = inst.min_batch_ss
    min_b_hs = inst.min_batch_hs
    min_b_sl = inst.min_batch_sl
    min_b_hl = inst.min_batch_hl
    min_b_sh = inst.min_batch_sh

    ss_by_pair: Dict[Tuple[int, int], Any] = {(info[0], info[1]): info for info in ss_arcs_info}
    hs_by_pair: Dict[Tuple[int, int], Any] = {(info[0], info[1]): info for info in hs_arcs_info}

    for t in range(n_t):
        # Add period arrivals
        I_a += ret_a_s[:, :, t]
        I_b_store += inst.returns_b[:, :, t, s]
        I_c += inst.returns_c[:, :, t, s]
        dem_rem = dem_s[:, :, t].copy()

        fut_dem_t = fut_dem_s[:, :, t]  # (I, K) demand in t+1..last_t
        fut_ret_a_t = fut_ret_a_s[:, :, t]  # (I, K) Grade A returns in t+1..last_t

        price_a_t = inst.price_a[:, t]
        price_a_next = inst.price_a[:, t + 1] if t < last_t else price_a_t
        price_b_t = inst.price_b_store[:, t]
        price_b_next = inst.price_b_store[:, t + 1] if t < last_t else price_b_t
        res_a = inst.residual_a

        # ------------------------------------------------------------------
        # 1. Grade A Local Store Re-injection
        # ------------------------------------------------------------------
        for i in inst.stores:
            ks = store_sku_arr[i]
            if ks.size == 0:
                continue
            opp = res_a[ks] if t == last_t else 0.0
            net_u = price_a_t[ks] - inst.insp_cost[i] - opp
            sell_mask = net_u > 0.0
            q_loc = np.where(sell_mask, np.minimum(I_a[i, ks], dem_rem[i, ks]), 0.0)
            I_a[i, ks] -= q_loc
            dem_rem[i, ks] -= q_loc
            s_q = float(q_loc.sum())
            if s_q > 0.0:
                qa_tot += s_q
                period_rows[t]["grade_a_local"] += s_q
                rev += float(q_loc.dot(price_a_t[ks]))
                ref_insp_cost += s_q * float(inst.insp_cost[i])
                if primal_sc is not None:
                    primal_sc["q_a"][i, ks, t] += q_loc

        # ------------------------------------------------------------------
        # 2. Grade A Store-to-Store Lateral Transshipment (future-aware + dirty cache)
        # ------------------------------------------------------------------
        own_fut_need_a = np.maximum(0.0, fut_dem_t - fut_ret_a_t) if t < last_t else None
        fut_def_store_a = np.maximum(0.0, own_fut_need_a - I_a) if t < last_t else None
        rem_t_f = float(last_t - t)
        is_last = t == last_t

        def _score_ss_info(info):
            i, j, sks, m_k, vc, fc, hi, hj, insp_i, insp_j, cap_e, _ = info
            ia_i = I_a[i, sks]
            if float(ia_i.sum()) < min_b_ss - 1e-9:
                return None
            if is_last:
                avail = np.minimum(ia_i, dem_rem[j, sks])
                if float(avail.sum()) < min_b_ss - 1e-9:
                    return None
                opp = res_a[sks] - hi
                gain = price_a_t[sks] - insp_j - vc - opp
                packed = _pack_profitable_arc(avail, gain, cap_e, min_b_ss, fc)
                if packed is None:
                    return None
                return packed, m_k, False

            own_i = own_fut_need_a[i, sks]
            dem_j = dem_rem[j, sks]
            exc_i = np.maximum(0.0, ia_i - own_i)
            a_now_exc = np.minimum(exc_i, dem_j)
            rem_dem_j_after = dem_j - a_now_exc
            a_now_own = np.minimum(ia_i - exc_i, rem_dem_j_after)
            rem_exc_i = exc_i - a_now_exc
            a_fut = np.minimum(rem_exc_i, fut_def_store_a[j, sks])

            if float(a_now_exc.sum() + a_now_own.sum() + a_fut.sum()) < min_b_ss - 1e-9:
                return None

            opp_exc = res_a[sks] - hi * rem_t_f
            pa_t_sks = price_a_t[sks]
            pa_n_sks = price_a_next[sks]
            g_now_exc = pa_t_sks - insp_j - vc - opp_exc
            g_now_own = (pa_t_sks - insp_j - vc) - (pa_n_sks - insp_i - hi)
            g_fut = pa_n_sks - insp_j - vc - hj - opp_exc

            avail_all = np.empty(3 * m_k, dtype=float)
            avail_all[:m_k] = a_now_exc
            avail_all[m_k : 2 * m_k] = a_now_own
            avail_all[2 * m_k :] = a_fut
            gain_all = np.empty(3 * m_k, dtype=float)
            gain_all[:m_k] = g_now_exc
            gain_all[m_k : 2 * m_k] = g_now_own
            gain_all[2 * m_k :] = g_fut
            packed = _pack_profitable_arc(avail_all, gain_all, cap_e, min_b_ss, fc)
            if packed is None:
                return None
            return packed, m_k, True

        cand_ss = []
        ss_cache: Dict[Tuple[int, int], Any] = {}
        for info in ss_arcs_info:
            res_s = _score_ss_info(info)
            if res_s is not None:
                i, j = info[0], info[1]
                cand_ss.append((res_s[0][3], i, j))
                ss_cache[(i, j)] = res_s

        if cand_ss:
            cand_ss.sort(reverse=True)
            dirty_ss = np.zeros(n_i, dtype=bool)
            for _, i, j in cand_ss:
                info = ss_by_pair[(i, j)]
                if dirty_ss[i] or dirty_ss[j]:
                    res_s = _score_ss_info(info)
                    if res_s is None:
                        continue
                else:
                    res_s = ss_cache[(i, j)]

                (sel_idxs, q_arr, ship_tot, _), m_k, has_tiers = res_s
                sks = info[2]
                q_now_vec = np.zeros(m_k, dtype=float)
                q_fut_vec = np.zeros(m_k, dtype=float)
                if not has_tiers:
                    q_now_vec[sel_idxs] = q_arr
                else:
                    for pos_idx, qv in zip(sel_idxs.tolist(), q_arr.tolist()):
                        if pos_idx < 2 * m_k:
                            q_now_vec[pos_idx % m_k] += qv
                        else:
                            q_fut_vec[pos_idx - 2 * m_k] += qv

                q_tot_vec = q_now_vec + q_fut_vec
                nz = q_tot_vec > 1e-12
                if not nz.any():
                    continue
                k_nz = sks[nz]
                qn_nz = q_now_vec[nz]
                qf_nz = q_fut_vec[nz]
                qt_nz = q_tot_vec[nz]

                I_a[i, k_nz] -= qt_nz
                dem_rem[j, k_nz] -= qn_nz
                I_a[j, k_nz] += qf_nz
                if not is_last:
                    fut_def_store_a[i, k_nz] = np.maximum(0.0, own_fut_need_a[i, k_nz] - I_a[i, k_nz])
                    fut_def_store_a[j, k_nz] = np.maximum(0.0, own_fut_need_a[j, k_nz] - I_a[j, k_nz])
                dirty_ss[i] = True
                dirty_ss[j] = True

                vc_ij, fc_ij, carb_ij = info[4], info[5], info[11]
                now_sum = float(qn_nz.sum())
                qa_tot += now_sum
                xss_tot += ship_tot
                period_rows[t]["grade_a_local"] += now_sum
                period_rows[t]["grade_a_transshipped"] += ship_tot
                if now_sum > 0.0:
                    rev += float(qn_nz.dot(price_a_t[k_nz]))
                    ref_insp_cost += now_sum * info[9]
                tc_cost += ship_tot * vc_ij
                carbon_kg += ship_tot * carb_ij
                disp_spot_cost += fc_ij
                if collect_details:
                    edge_ss_vol[(i, j)] += ship_tot
                if primal_sc is not None:
                    primal_sc["y_ss"][(i, j, t)] = 1.0
                    primal_sc["q_a"][j, k_nz, t] += qn_nz
                    for k_val, q_val in zip(k_nz.tolist(), qt_nz.tolist()):
                        primal_sc["x_ss"][(i, j, int(k_val), t)] = q_val

        # ------------------------------------------------------------------
        # 3. Grade B Store Refurbished Sales & Hub-to-Store Dispatch (from t-1 I_b_fin)
        #    Executed BEFORE w_ref[t] so I_b_fin reflects exact post-dispatch stock.
        # ------------------------------------------------------------------
        for i in inst.stores:
            ks = store_sku_arr[i]
            if ks.size == 0:
                continue
            opp_br = 0.50 * res_a[ks] if is_last else 0.0
            sell_mask = (price_b_t[ks] - opp_br) > 0.0
            q_prev = np.where(sell_mask, np.minimum(I_b_ret[i, ks], dem_rem[i, ks]), 0.0)
            s_prev = float(q_prev.sum())
            if s_prev > 0.0:
                I_b_ret[i, ks] -= q_prev
                dem_rem[i, ks] -= q_prev
                qb_tot += s_prev
                rev += float(q_prev.dot(price_b_t[ks]))
                if primal_sc is not None:
                    primal_sc["q_b"][i, ks, t] += q_prev

        # Net future store demand (t+1..last_t) uncovered by Grade A or pre-positioned Grade B
        net_fut_store_dem = (
            np.maximum(0.0, fut_dem_t - I_a - fut_ret_a_t - I_b_ret)
            if not is_last
            else None
        )

        if t > 0:
            def _score_hs_info(info):
                h, j, sks, m_k, vc, fc, hh, hj, cap_e, _ = info
                fin_h = I_b_fin[h, sks]
                if float(fin_h.sum()) < min_b_hs - 1e-9:
                    return None
                a_now = np.minimum(fin_h, dem_rem[j, sks])
                if is_last:
                    if float(a_now.sum()) < min_b_hs - 1e-9:
                        return None
                    alt_hub = np.maximum(best_hl_net[h, sks, t], -hh) if tot_out_cap_wk > 1e-6 else -hh
                    g_now = price_b_t[sks] - vc - alt_hub
                    packed = _pack_profitable_arc(a_now, g_now, cap_e, min_b_hs, fc)
                    if packed is None:
                        return None
                    return packed, m_k, False

                rem_fin = fin_h - a_now
                a_fut = np.minimum(rem_fin, net_fut_store_dem[j, sks])
                if float(a_now.sum() + a_fut.sum()) < min_b_hs - 1e-9:
                    return None
                alt_hub = np.maximum(best_hl_net[h, sks, t], -hh) if tot_out_cap_wk > 1e-6 else -hh
                g_now = price_b_t[sks] - vc - alt_hub
                g_fut = price_b_next[sks] - hj - vc - alt_hub
                avail_all = np.empty(2 * m_k, dtype=float)
                avail_all[:m_k] = a_now
                avail_all[m_k:] = a_fut
                gain_all = np.empty(2 * m_k, dtype=float)
                gain_all[:m_k] = g_now
                gain_all[m_k:] = g_fut
                packed = _pack_profitable_arc(avail_all, gain_all, cap_e, min_b_hs, fc)
                if packed is None:
                    return None
                return packed, m_k, True

            cand_hs = []
            hs_cache: Dict[Tuple[int, int], Any] = {}
            for info in hs_arcs_info:
                res_hs = _score_hs_info(info)
                if res_hs is not None:
                    h, j = info[0], info[1]
                    cand_hs.append((res_hs[0][3], h, j))
                    hs_cache[(h, j)] = res_hs

            if cand_hs:
                cand_hs.sort(reverse=True)
                dirty_hs_h = np.zeros(n_h, dtype=bool)
                dirty_hs_j = np.zeros(n_i, dtype=bool)
                for _, h, j in cand_hs:
                    info = hs_by_pair[(h, j)]
                    if dirty_hs_h[h] or dirty_hs_j[j]:
                        res_hs = _score_hs_info(info)
                        if res_hs is None:
                            continue
                    else:
                        res_hs = hs_cache[(h, j)]

                    (sel_idxs, q_arr, ship_tot, _), m_k, has_tiers = res_hs
                    sks = info[2]
                    q_now_vec = np.zeros(m_k, dtype=float)
                    q_fut_vec = np.zeros(m_k, dtype=float)
                    if not has_tiers:
                        q_now_vec[sel_idxs] = q_arr
                    else:
                        for pos_idx, qv in zip(sel_idxs.tolist(), q_arr.tolist()):
                            if pos_idx < m_k:
                                q_now_vec[pos_idx] += qv
                            else:
                                q_fut_vec[pos_idx - m_k] += qv

                    q_tot_vec = q_now_vec + q_fut_vec
                    nz = q_tot_vec > 1e-12
                    if not nz.any():
                        continue
                    k_nz = sks[nz]
                    qn_nz = q_now_vec[nz]
                    qf_nz = q_fut_vec[nz]
                    qt_nz = q_tot_vec[nz]

                    I_b_fin[h, k_nz] -= qt_nz
                    dem_rem[j, k_nz] -= qn_nz
                    I_b_ret[j, k_nz] += qf_nz
                    if not is_last:
                        net_fut_store_dem[j, k_nz] = np.maximum(0.0, net_fut_store_dem[j, k_nz] - qf_nz)
                    dirty_hs_h[h] = True
                    dirty_hs_j[j] = True

                    vc_hj, fc_hj, carb_hj = info[4], info[5], info[9]
                    now_sum = float(qn_nz.sum())
                    qb_tot += now_sum
                    xhs_tot += ship_tot
                    if now_sum > 0.0:
                        rev += float(qn_nz.dot(price_b_t[k_nz]))
                    tc_cost += ship_tot * vc_hj
                    carbon_kg += ship_tot * carb_hj
                    disp_spot_cost += fc_hj
                    if collect_details:
                        edge_hs_vol[(h, j)] += ship_tot
                    if primal_sc is not None:
                        primal_sc["y_hs"][(h, j, t)] = 1.0
                        primal_sc["q_b"][j, k_nz, t] += qn_nz
                        for k_val, q_val in zip(k_nz.tolist(), qt_nz.tolist()):
                            primal_sc["x_hs"][(h, j, int(k_val), t)] = q_val

        # Compute net future store demand per hub catchment (after Grade A & I_b_ret, split across hubs)
        hub_net_dem_future = np.zeros((n_h, n_k), dtype=float)
        if not is_last:
            for h in inst.hubs:
                for j in inst.out_hs[h]:
                    sks_j = store_sku_arr[j]
                    hub_net_dem_future[h, sks_j] += net_fut_store_dem[j, sks_j] / hs_in_deg[j]

        # ------------------------------------------------------------------
        # 4. Outlet Allocation: Grade C Clearance & Overflow Grade B Hub->Outlet
        # ------------------------------------------------------------------
        outlet_cap_rem = inst.outlet_cap.copy()

        # Reserve ONLY net future store demand uncovered by Grade A (never hoard unnecessarily!)
        hl_avail = np.zeros((n_h, n_k), dtype=float)
        if t > 0:
            if is_last:
                hl_avail = I_b_fin.copy()
            else:
                for h in inst.hubs:
                    sks = hub_sku_arr[h]
                    hold_worth_store = (
                        price_b_next[sks] - min_hs_by_h[h] - inst.hold_hub[h]
                    ) > best_hl_net[h, sks, t]
                    reserved = np.where(
                        hold_worth_store,
                        np.minimum(I_b_fin[h, sks], hub_net_dem_future[h, sks]),
                        0.0,
                    )
                    hl_avail[h, sks] = np.maximum(0.0, I_b_fin[h, sks] - reserved)

        cand_out = []
        for i, l, sks, vc_sl, fc_sl, cap_sl, carb_sl in sl_arcs_info:
            avail = I_c[i, sks]
            if float(avail.sum()) < min_b_sl - 1e-9:
                continue
            unit_gain = (
                inst.salvage_c[sks, l, t]
                - vc_sl
                + inst.disposal_cost[sks]
                - dual_out[l, t]
            )
            packed = _pack_profitable_arc(avail, unit_gain, cap_sl, min_b_sl, fc_sl)
            if packed is not None:
                cand_out.append((packed[3] / packed[2], "SL", i, l, sks, vc_sl, fc_sl, cap_sl, carb_sl))

        if t > 0:
            for h, l, sks, vc_hl, fc_hl, cap_hl, carb_hl in hl_arcs_info:
                avail = hl_avail[h, sks]
                if float(avail.sum()) < min_b_hl - 1e-9:
                    continue
                unit_gain = (
                    inst.price_b_outlet[sks, l, t]
                    - vc_hl
                    + inst.hold_hub[h]
                    - dual_out[l, t]
                )
                packed = _pack_profitable_arc(avail, unit_gain, cap_hl, min_b_hl, fc_hl)
                if packed is not None:
                    cand_out.append((packed[3] / packed[2], "HL", h, l, sks, vc_hl, fc_hl, cap_hl, carb_hl))

        cand_out.sort(reverse=True)
        for _, kind, u, l, sks, vc_e, fc_e, cap_e, carb_e in cand_out:
            cap_l = float(outlet_cap_rem[l])
            if kind == "SL":
                avail = I_c[u, sks]
                unit_gain = (
                    inst.salvage_c[sks, l, t]
                    - vc_e
                    + inst.disposal_cost[sks]
                    - dual_out[l, t]
                )
                packed = _pack_profitable_arc(
                    avail, unit_gain, min(cap_e, cap_l), min_b_sl, fc_e
                )
                if packed is not None:
                    sel_idxs, q_arr, ship_tot, _ = packed
                    k_arr = sks[sel_idxs]
                    true_gain = float(
                        q_arr.dot(
                            inst.salvage_c[k_arr, l, t] - vc_e + inst.disposal_cost[k_arr]
                        )
                    ) - fc_e
                    if true_gain <= 0.0:
                        continue
                    I_c[u, k_arr] -= q_arr
                    outlet_cap_rem[l] -= ship_tot
                    xsl_tot += ship_tot
                    period_rows[t]["grade_c_liquidated"] += ship_tot
                    rev += float(q_arr.dot(inst.salvage_c[k_arr, l, t]))
                    tc_cost += ship_tot * vc_e
                    carbon_kg += ship_tot * carb_e
                    disp_spot_cost += fc_e
                    if collect_details:
                        edge_sl_vol[(u, l)] += ship_tot
                    if primal_sc is not None:
                        primal_sc["y_sl"][(u, l, t)] = 1.0
                        for k_val, q_val in zip(k_arr.tolist(), q_arr.tolist()):
                            primal_sc["x_sl"][(u, l, int(k_val), t)] = q_val
            else:
                avail = np.minimum(I_b_fin[u, sks], hl_avail[u, sks])
                unit_gain = (
                    inst.price_b_outlet[sks, l, t]
                    - vc_e
                    + inst.hold_hub[u]
                    - dual_out[l, t]
                )
                packed = _pack_profitable_arc(
                    avail, unit_gain, min(cap_e, cap_l), min_b_hl, fc_e
                )
                if packed is not None:
                    sel_idxs, q_arr, ship_tot, _ = packed
                    k_arr = sks[sel_idxs]
                    true_gain = float(
                        q_arr.dot(
                            inst.price_b_outlet[k_arr, l, t] - vc_e + inst.hold_hub[u]
                        )
                    ) - fc_e
                    if true_gain <= 0.0:
                        continue
                    I_b_fin[u, k_arr] -= q_arr
                    hl_avail[u, k_arr] -= q_arr
                    outlet_cap_rem[l] -= ship_tot
                    xhl_tot += ship_tot
                    rev += float(q_arr.dot(inst.price_b_outlet[k_arr, l, t]))
                    tc_cost += ship_tot * vc_e
                    carbon_kg += ship_tot * carb_e
                    disp_spot_cost += fc_e
                    if collect_details:
                        edge_hl_vol[(u, l)] += ship_tot
                    if primal_sc is not None:
                        primal_sc["y_hl"][(u, l, t)] = 1.0
                        for k_val, q_val in zip(k_arr.tolist(), q_arr.tolist()):
                            primal_sc["x_hl"][(u, l, int(k_val), t)] = q_val

        # Track regional connected outlet load deficit cleanly
        for l in inst.outlets:
            reg_c = sum(float(I_c[i].sum()) for i in sl_by_l[l])
            reg_b = sum(float(hl_avail[h].sum()) for h in hl_by_l[l])
            out_load_deficit[l, t] = (reg_c + reg_b) - float(outlet_cap_rem[l])

        # Dispose unrouted Grade C when final period or next-period coupled salvage doesn't pay holding
        for i in inst.stores:
            ks = store_sku_arr[i]
            if ks.size == 0:
                continue
            rem_c = I_c[i, ks]
            if not (rem_c > 1e-9).any():
                continue
            if is_last:
                u_d = rem_c.copy()
                I_c[i, ks] = 0.0
            else:
                best_next_salv = best_sl_net[i, ks, t + 1]
                hold_worth = (best_next_salv - inst.hold_store[i]) > -inst.disposal_cost[ks]
                u_d = np.where(hold_worth, 0.0, rem_c)
                I_c[i, ks] -= u_d
            s_d = float(u_d.sum())
            if s_d > 0.0:
                udisp_tot += s_d
                period_rows[t]["grade_c_disposed"] += s_d
                hold_disp_wo_cost += float(u_d.dot(inst.disposal_cost[ks]))
                if primal_sc is not None:
                    primal_sc["u_disp"][i, ks, t] += u_d

        # ------------------------------------------------------------------
        # 5. Grade B Store-to-Hub Collection (Multi-Hub Spillover & Capacity Aware)
        # ------------------------------------------------------------------
        hub_cap_t = hub_cap_all[:, t]
        if not is_last:
            t_next = t + 1
            rem_hub_cap = hub_cap_all[:, t:last_t].sum(axis=1) - I_b_hub.sum(axis=1)
            for i in inst.stores:
                sks = store_sku_arr[i]
                if sks.size == 0:
                    continue
                used_hubs = set()
                while True:
                    avail_b = I_b_store[i, sks]
                    if float(avail_b.sum()) < min_b_sh - 1e-9:
                        break

                    best_h = -1
                    best_score = -1e18
                    best_order: Optional[np.ndarray] = None
                    best_amts: Optional[np.ndarray] = None
                    best_ship = 0.0

                    for h in inst.out_sh[i]:
                        if h in used_hubs:
                            continue
                        cap_rem_h = float(rem_hub_cap[h])
                        if cap_rem_h < min_b_sh - 1e-9:
                            continue

                        out_val_h = best_hl_net[h, sks, t_next]
                        store_val_h = price_b_next[sks] - min_hs_by_h[h]
                        in_store_dem = hub_net_dem_future[h, sks] > 0.5
                        est_val = np.where(
                            in_store_dem,
                            np.maximum(store_val_h, out_val_h),
                            out_val_h,
                        )
                        unit_margin = (
                            est_val
                            - inst.refurb_cost[h, sks]
                            - inst.var_cost_sh[(i, h)]
                            - dual_hub[h, t]
                            + (inst.writeoff_b[sks] if t == last_t - 1 else inst.hold_store[i])
                        )
                        spot_fee = 0.0 if v_sh.get((i, h, t), 0) == 1 else inst.spot_cost_sh[(i, h)]
                        fixed_fee = float(inst.fixed_sh[(i, h)]) + spot_fee
                        eff_cap = min(float(inst.cap_sh[(i, h)]), cap_rem_h)
                        packed = _pack_profitable_arc(
                            avail_b, unit_margin, eff_cap, min_b_sh, fixed_fee
                        )
                        if packed is not None and packed[3] > best_score:
                            best_score = packed[3]
                            best_h = h
                            best_order = packed[0]
                            best_amts = packed[1]
                            best_ship = packed[2]

                    if best_h < 0 or best_order is None or best_amts is None:
                        break

                    used_hubs.add(best_h)
                    k_arr = sks[best_order]
                    q_arr = best_amts

                    if t < last_t - 1 and v_sh.get((i, best_h, t), 0) == 0:
                        fixed_fee = inst.fixed_sh[(i, best_h)] + inst.spot_cost_sh[(i, best_h)]
                        next_arr_b = float(inst.returns_b[i, sks, t + 1, s].sum())
                        price_decay = float(
                            q_arr.dot(np.maximum(0.0, price_b_t[k_arr] - price_b_next[k_arr]))
                        )
                        hold_plus_decay = best_ship * float(inst.hold_store[i]) + price_decay
                        hub_slack_now = float(hub_cap_t[best_h]) - float(I_b_hub[best_h].sum())
                        if (
                            next_arr_b >= 1.0
                            and best_ship + next_arr_b <= float(inst.cap_sh[(i, best_h)])
                            and hold_plus_decay < 0.72 * fixed_fee
                            and hub_slack_now < best_ship
                            and float(hub_cap_all[best_h, t + 1]) > 1e-9
                        ):
                            break

                    I_b_store[i, k_arr] -= q_arr
                    I_b_hub[best_h, k_arr] += q_arr
                    rem_hub_cap[best_h] -= best_ship
                    xsh_tot += best_ship
                    y_sh_active[sh_edge_idx[(i, best_h)], t] = 1.0
                    tc_cost += best_ship * float(inst.var_cost_sh[(i, best_h)])
                    carbon_kg += best_ship * float(inst.carbon_kg_sh[(i, best_h)])
                    spot_fee = 0.0 if v_sh.get((i, best_h, t), 0) == 1 else float(inst.spot_cost_sh[(i, best_h)])
                    disp_spot_cost += float(inst.fixed_sh[(i, best_h)]) + spot_fee
                    if collect_details:
                        edge_sh_vol[(i, best_h)] += best_ship
                    if primal_sc is not None:
                        primal_sc["y_sh"][(i, best_h, t)] = 1.0
                        primal_sc["s_sh"][(i, best_h, t)] = 0.0 if v_sh.get((i, best_h, t), 0) == 1 else 1.0
                        for k_val, q_val in zip(k_arr.tolist(), q_arr.tolist()):
                            primal_sc["x_sh"][(i, best_h, int(k_val), t)] = q_val

        # ------------------------------------------------------------------
        # 6. Grade B Hub Refurbishment (1-Week Turnaround: enters I_b_fin at t+1)
        #    Executed AFTER Steps 3 & 4 so I_b_fin[h] is the exact post-dispatch carryover!
        # ------------------------------------------------------------------
        w_ref_buf = np.zeros((n_h, n_k), dtype=float)
        if not is_last:
            t_next = t + 1
            for h in inst.hubs:
                cap_h = float(hub_cap_t[h])
                sks = hub_sku_arr[h]
                if sks.size == 0:
                    continue
                avail_h = I_b_hub[h, sks]
                tot_backlog = float(avail_h.sum())
                hub_load_deficit[h, t] = tot_backlog - cap_h
                if cap_h <= 1e-9 or tot_backlog <= 1e-9:
                    continue

                out_val_h = best_hl_net[h, sks, t_next]
                store_val_h = price_b_next[sks] - min_hs_by_h[h]
                in_dem = hub_net_dem_future[h, sks] > 0.5
                downstream_val = np.where(in_dem, np.maximum(store_val_h, out_val_h), out_val_h)
                ref_score = (
                    downstream_val
                    - inst.refurb_cost[h, sks]
                    + (inst.writeoff_b[sks] if t == last_t - 1 else inst.hold_hub[h])
                )

                pos = (ref_score > 0.0) & (avail_h > 1e-9)
                if not pos.any():
                    continue
                idxs = np.flatnonzero(pos)
                order = idxs[np.argsort(-ref_score[idxs])]
                if t == last_t - 1:
                    dem_last_net = float(hub_net_dem_future[h, sks].sum())
                    hub_out_cap = sum(float(inst.outlet_cap[l]) for l in inst.out_hl[h])
                    max_absorb = dem_last_net + min(tot_out_cap_wk, hub_out_cap)
                    cap_left = min(cap_h, max(0.0, max_absorb - float(I_b_fin[h, sks].sum())))
                else:
                    cap_left = cap_h

                for idx in order:
                    if cap_left <= 1e-9:
                        break
                    amt = min(float(avail_h[idx]), cap_left)
                    if amt <= 1e-9:
                        continue
                    k_id = int(sks[idx])
                    I_b_hub[h, k_id] -= amt
                    w_ref_buf[h, k_id] += amt
                    wref_tot += amt
                    hub_tp[h, t] += amt
                    period_rows[t]["grade_b_refurbished"] += amt
                    ref_insp_cost += amt * float(inst.refurb_cost[h, k_id])
                    cap_left -= amt
                    if primal_sc is not None:
                        primal_sc["w_ref"][h, k_id, t] += amt

        # ------------------------------------------------------------------
        # 7. End-of-Period Holding Costs, Primal State Snapshot & 1-Week Lag Transfer
        # ------------------------------------------------------------------
        hold_disp_wo_cost += float(
            inst.hold_store.dot((I_a + I_b_store + I_b_ret + I_c).sum(axis=1))
        )
        hold_disp_wo_cost += float(inst.hold_hub.dot((I_b_hub + I_b_fin).sum(axis=1)))

        if primal_sc is not None:
            primal_sc["I_a"][:, :, t] = I_a
            primal_sc["I_b_store"][:, :, t] = I_b_store
            primal_sc["I_b_ret"][:, :, t] = I_b_ret
            primal_sc["I_c"][:, :, t] = I_c
            primal_sc["I_b_hub"][:, :, t] = I_b_hub
            primal_sc["I_b_fin"][:, :, t] = I_b_fin

        if is_last:
            rev += float(I_a.sum(axis=0).dot(res_a))
            rev += float(I_b_ret.sum(axis=0).dot(0.50 * res_a))
            hold_disp_wo_cost += float(
                (I_b_store.sum(axis=0) + I_b_hub.sum(axis=0)).dot(inst.writeoff_b)
            )
            hold_disp_wo_cost += float(I_c.sum(axis=0).dot(inst.disposal_cost))

        # Refurbished units finished in week t enter finished stock for week t+1
        I_b_fin += w_ref_buf

    return {
        "rev": rev,
        "tc_cost": tc_cost,
        "disp_spot_cost": disp_spot_cost,
        "ref_insp_cost": ref_insp_cost,
        "hold_disp_wo_cost": hold_disp_wo_cost,
        "carbon_kg": carbon_kg,
        "qa_tot": qa_tot,
        "qb_tot": qb_tot,
        "xss_tot": xss_tot,
        "xsh_tot": xsh_tot,
        "wref_tot": wref_tot,
        "xhs_tot": xhs_tot,
        "xhl_tot": xhl_tot,
        "xsl_tot": xsl_tot,
        "udisp_tot": udisp_tot,
        "hub_load_deficit": hub_load_deficit,
        "out_load_deficit": out_load_deficit,
        "hub_tp": hub_tp,
        "y_sh_active": y_sh_active,
        "period_rows": period_rows,
        "edge_ss_vol": edge_ss_vol,
        "edge_sh_vol": edge_sh_vol,
        "edge_hs_vol": edge_hs_vol,
        "edge_sl_vol": edge_sl_vol,
        "edge_hl_vol": edge_hl_vol,
        "primal_sc": primal_sc,
    }


def _evaluate_stage1_primal(
    inst: NetworkInstance,
    z_base: np.ndarray,
    z_surge: np.ndarray,
    v_sh: Dict[Tuple[int, int, int], int],
    dual_hub: Optional[np.ndarray] = None,
    dual_out: Optional[np.ndarray] = None,
    collect_details: bool = False,
    collect_primal: bool = False,
    cache: Optional[_HeuristicCache] = None,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Evaluate expected total profit for a given Stage-1 commitment across all scenarios."""
    if cache is None:
        cache = _build_heuristic_cache(inst)
    s1_cost = float(
        np.sum(z_base * inst.hub_fixed_base[:, None] + z_surge * inst.hub_fixed_surge[:, None])
    )
    for (i, h, t), val in v_sh.items():
        if val == 1:
            s1_cost += float(inst.res_cost_sh[(i, h)])

    sc_outs = [
        _rollout_scenario(
            inst,
            s,
            z_base,
            z_surge,
            v_sh,
            dual_hub=dual_hub,
            dual_out=dual_out,
            collect_details=collect_details,
            collect_primal=collect_primal,
            cache=cache,
        )
        for s in inst.scenarios
    ]
    exp_s2 = 0.0
    for s, out in zip(inst.scenarios, sc_outs):
        s2_profit = (
            out["rev"]
            - out["tc_cost"]
            - out["disp_spot_cost"]
            - out["ref_insp_cost"]
            - out["hold_disp_wo_cost"]
        )
        exp_s2 += float(inst.prob[s]) * s2_profit
    return exp_s2 - s1_cost, s1_cost, sc_outs


def _optimal_v_sh_from_rollouts(
    inst: NetworkInstance,
    sc_outs: List[Dict[str, Any]],
    z_base: np.ndarray,
) -> Dict[Tuple[int, int, int], int]:
    """Closed-form optimal v_sh given expected Stage-2 dispatch frequencies."""
    n_t = len(inst.periods)
    last_t = n_t - 1
    exp_disp = np.zeros((len(inst.edges_sh), n_t), dtype=float)
    for s, out in zip(inst.scenarios, sc_outs):
        exp_disp += float(inst.prob[s]) * out["y_sh_active"]

    v_sh: Dict[Tuple[int, int, int], int] = {}
    for e_idx, (i, h) in enumerate(inst.edges_sh):
        spot_c = float(inst.spot_cost_sh[(i, h)])
        res_c = float(inst.res_cost_sh[(i, h)])
        for t in inst.periods:
            if t == last_t or float(np.sum(z_base[h, t:last_t])) <= 0.0:
                v_sh[(i, h, t)] = 0
            else:
                v_sh[(i, h, t)] = 1 if exp_disp[e_idx, t] * spot_c > res_c + 1e-9 else 0
    return v_sh


def _select_stage1_commitments(
    inst: NetworkInstance, dual_hub: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]:
    """Initial Stage-1 shift & trunk-lane commitment using arc-weighted economics & 1-week lag."""
    n_h = len(inst.hubs)
    n_t = len(inst.periods)
    n_s = len(inst.scenarios)
    last_t = n_t - 1
    if dual_hub is None:
        dual_hub = np.zeros((n_h, n_t), dtype=float)

    primary_hub = {i: inst.out_sh[i][0] for i in inst.stores}
    load_ht_s = np.zeros((n_h, n_t, n_s), dtype=float)
    for i in inst.stores:
        h0 = primary_hub[i]
        load_ht_s[h0] += np.sum(inst.returns_b[i, inst.store_skus[i], :, :], axis=0)

    avg_sh_h = np.array(
        [
            np.mean([inst.var_cost_sh[(i, h)] for i in inst.in_sh[h]]) if inst.in_sh[h] else 1.8
            for h in inst.hubs
        ]
    )
    avg_hs_h = np.array(
        [
            np.mean([inst.var_cost_hs[(h, j)] for j in inst.out_hs[h]]) if inst.out_hs[h] else 1.8
            for h in inst.hubs
        ]
    )
    avg_ref_h = np.array(
        [
            float(np.mean(inst.refurb_cost[h, inst.hub_skus[h]])) if inst.hub_skus[h] else 8.5
            for h in inst.hubs
        ]
    )

    z_base = np.zeros((n_h, n_t), dtype=float)
    z_surge = np.zeros((n_h, n_t), dtype=float)

    for h in inst.hubs:
        sks_h = np.array(inst.hub_skus[h], dtype=int)
        wo_h = float(np.mean(inst.writeoff_b[sks_h])) if sks_h.size else 9.0
        for t in range(last_t):  # t == last_t closed due to 1-week refurbishment lag
            t_next = t + 1
            mean_pb = (
                float(np.mean(inst.price_b_store[sks_h, t_next]))
                if sks_h.size
                else float(np.mean(inst.price_b_store[:, t_next]))
            )
            margin_b = mean_pb - avg_ref_h[h] - avg_sh_h[h] - avg_hs_h[h] + 0.30 * wo_h
            exp_base_tp = float(np.dot(inst.prob, np.minimum(load_ht_s[h, t], inst.hub_base_cap[h])))
            if exp_base_tp * margin_b > float(inst.hub_fixed_base[h]):
                z_base[h, t] = 1.0
                overflow_s = np.maximum(0.0, load_ht_s[h, t] - inst.hub_base_cap[h])
                exp_surge_tp = float(np.dot(inst.prob, np.minimum(overflow_s, inst.hub_surge_cap[h])))
                eff_margin = margin_b if t == last_t - 1 else min(margin_b, 0.55 * margin_b + 0.4 * dual_hub[h, t])
                if exp_surge_tp * eff_margin > float(inst.hub_fixed_surge[h]):
                    z_surge[h, t] = 1.0

    # Shift-conditional & cost-aware trunk-lane reservation screening
    v_sh: Dict[Tuple[int, int, int], int] = {}
    for (i, h) in inst.edges_sh:
        spot_c = float(inst.spot_cost_sh[(i, h)])
        res_c = float(inst.res_cost_sh[(i, h)])
        fixed_c = float(inst.fixed_sh[(i, h)])
        sks_i = inst.store_skus[i]
        for t in inst.periods:
            if t == last_t or h != primary_hub[i] or z_base[h, t] < 0.5:
                v_sh[(i, h, t)] = 0
                continue
            store_b_t_s = np.sum(inst.returns_b[i, sks_i, t, :], axis=0)
            min_profitable_batch = max(inst.min_batch_sh, fixed_c / 8.0)
            p_dispatch = float(np.dot(inst.prob, (store_b_t_s >= min_profitable_batch).astype(float)))
            v_sh[(i, h, t)] = 1 if p_dispatch * spot_c > res_c else 0

    return z_base, z_surge, v_sh


def _optimize_stage1_local_search(
    inst: NetworkInstance,
    init_z_base: np.ndarray,
    init_z_surge: np.ndarray,
    init_v_sh: Dict[Tuple[int, int, int], int],
    max_shift_evals: Optional[int] = None,
    cache: Optional[_HeuristicCache] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int], List[Dict[str, Any]]]:
    """Targeted multi-pass neighborhood search on hub shifts paired with closed-form v_sh updates."""
    if cache is None:
        cache = _build_heuristic_cache(inst)
    n_t = len(inst.periods)
    last_t = n_t - 1
    if max_shift_evals is None:
        # Scale search budget moderately with hub count while staying fast on Large/XL-250
        max_shift_evals = min(18, max(8, 2 * len(inst.hubs)))

    z_base = init_z_base.copy()
    z_surge = init_z_surge.copy()
    v_sh = dict(init_v_sh)

    best_obj, best_s1, sc_outs = _evaluate_stage1_primal(inst, z_base, z_surge, v_sh, cache=cache)

    # 1. Exact closed-form v_sh alignment pass
    v_cand = _optimal_v_sh_from_rollouts(inst, sc_outs, z_base)
    if v_cand != v_sh:
        obj_v, s1_v, outs_v = _evaluate_stage1_primal(inst, z_base, z_surge, v_cand, cache=cache)
        if obj_v > best_obj + 1e-6:
            best_obj, best_s1, sc_outs = obj_v, s1_v, outs_v
            v_sh = v_cand

    # 2. Rank borderline (h, t) shift flips by expected congestion / under-utilization
    evals_used = 0
    tried: set = set()
    for _pass in range(2):
        candidates: List[Tuple[float, str, int, int]] = []
        for h in inst.hubs:
            for t in range(last_t):
                exp_tp = float(sum(inst.prob[s] * sc_outs[s]["hub_tp"][h, t] for s in inst.scenarios))
                exp_def = float(sum(inst.prob[s] * sc_outs[s]["hub_load_deficit"][h, t] for s in inst.scenarios))
                max_def = max(float(sc_outs[s]["hub_load_deficit"][h, t]) for s in inst.scenarios)

                if z_base[h, t] > 0.5:
                    if z_surge[h, t] < 0.5 and (
                        exp_def > 0.08 * float(inst.hub_surge_cap[h])
                        or max_def > 0.35 * float(inst.hub_surge_cap[h])
                    ):
                        candidates.append((max(exp_def, 0.4 * max_def), "surge_on", h, t))
                    elif z_surge[h, t] > 0.5:
                        surge_used = max(0.0, exp_tp - float(inst.hub_base_cap[h]))
                        if surge_used < 0.85 * float(inst.hub_surge_cap[h]):
                            candidates.append((float(inst.hub_surge_cap[h]) - surge_used, "surge_off", h, t))
                    if z_surge[h, t] < 0.5 and exp_tp < 0.55 * float(inst.hub_base_cap[h]):
                        candidates.append((float(inst.hub_base_cap[h]) - exp_tp, "base_off", h, t))
                elif exp_def > 0.20 * float(inst.hub_base_cap[h]):
                    candidates.append((exp_def, "base_on", h, t))

        candidates.sort(reverse=True)
        improved_pass = False
        for _, action, h, t in candidates:
            if evals_used >= max_shift_evals:
                break
            key = (action, h, t)
            if key in tried:
                continue
            tried.add(key)
            zb_try = z_base.copy()
            zs_try = z_surge.copy()
            if action == "surge_on":
                zs_try[h, t] = 1.0
            elif action == "surge_off":
                zs_try[h, t] = 0.0
            elif action == "base_off":
                zb_try[h, t] = 0.0
                zs_try[h, t] = 0.0
            elif action == "base_on":
                zb_try[h, t] = 1.0

            evals_used += 1
            obj_t, s1_t, outs_t = _evaluate_stage1_primal(inst, zb_try, zs_try, v_sh, cache=cache)
            if obj_t > best_obj + 1e-6:
                best_obj, best_s1, sc_outs = obj_t, s1_t, outs_t
                z_base, z_surge = zb_try, zs_try
                improved_pass = True

        if improved_pass:
            v_cand2 = _optimal_v_sh_from_rollouts(inst, sc_outs, z_base)
            if v_cand2 != v_sh:
                obj_v2, s1_v2, outs_v2 = _evaluate_stage1_primal(inst, z_base, z_surge, v_cand2, cache=cache)
                if obj_v2 > best_obj + 1e-6:
                    best_obj, best_s1, sc_outs = obj_v2, s1_v2, outs_v2
                    v_sh = v_cand2
        else:
            break

    return best_obj, best_s1, z_base, z_surge, v_sh, sc_outs


def _solve_arc_knapsack(
    c_vec: np.ndarray,
    u_vec: np.ndarray,
    cap_agg: float,
    min_batch: float,
    fixed_cost: float,
) -> Tuple[float, float, np.ndarray]:
    """Solve single-arc 0-1 minimum-batch knapsack to exact global optimality (vectorized).

    Maximizes sum_k c_k x_k - fixed_cost * y
    subject to min_batch * y <= sum_k x_k <= cap_agg * y, 0 <= x_k <= u_k * y, y in {0, 1}.
    """
    n_k = c_vec.size
    if n_k == 0 or cap_agg < min_batch - 1e-9:
        return 0.0, 0.0, np.zeros(n_k, dtype=float)

    nz_mask = u_vec > 1e-12
    if not nz_mask.any():
        return 0.0, 0.0, np.zeros(n_k, dtype=float)

    pos_mask = nz_mask & (c_vec > 0.0)
    sum_pos = float(u_vec[pos_mask].sum()) if pos_mask.any() else 0.0

    # Fast path 1: positive SKUs alone satisfy min_batch and fit within cap_agg (no sort needed!)
    if min_batch - 1e-12 <= sum_pos <= cap_agg + 1e-12:
        prof = float(c_vec[pos_mask].dot(u_vec[pos_mask]))
        net = prof - fixed_cost
        if net > 0.0:
            x = np.zeros(n_k, dtype=float)
            x[pos_mask] = u_vec[pos_mask]
            return net, 1.0, x
        return 0.0, 0.0, np.zeros(n_k, dtype=float)

    # Fast path 2: positive SKUs exceed cap_agg -> sort positive SKUs by -c and cut at cap_agg
    if sum_pos > cap_agg + 1e-12:
        pos_idxs = np.flatnonzero(pos_mask)
        c_pos = c_vec[pos_idxs]
        u_pos = u_vec[pos_idxs]
        sub_ord = np.argsort(-c_pos, kind="mergesort")
        pos_idxs = pos_idxs[sub_ord]
        c_ord = c_pos[sub_ord]
        u_ord = u_pos[sub_ord]
        csum = u_ord.cumsum()
        cut = int(np.searchsorted(csum, cap_agg, side="left"))
        chosen = pos_idxs[: cut + 1]
        q_arr = u_ord[: cut + 1].copy()
        prev_sum = float(csum[cut - 1]) if cut > 0 else 0.0
        q_arr[-1] = min(float(q_arr[-1]), max(0.0, cap_agg - prev_sum))
        prof = float(q_arr.dot(c_ord[: q_arr.size]))
        net = prof - fixed_cost
        if net > 0.0:
            x = np.zeros(n_k, dtype=float)
            x[chosen] = q_arr
            return net, 1.0, x
        return 0.0, 0.0, np.zeros(n_k, dtype=float)

    # Case 3: sum_pos < min_batch -> must pad with least-negative SKUs up to min_batch
    nonpos_mask = nz_mask & (~pos_mask)
    if not nonpos_mask.any():
        return 0.0, 0.0, np.zeros(n_k, dtype=float)
    need_pad = min_batch - sum_pos
    np_idxs = np.flatnonzero(nonpos_mask)
    u_np = u_vec[np_idxs]
    if float(u_np.sum()) < need_pad - 1e-9:
        return 0.0, 0.0, np.zeros(n_k, dtype=float)
    c_np = c_vec[np_idxs]
    sub_ord = np.argsort(-c_np, kind="mergesort")
    np_idxs = np_idxs[sub_ord]
    c_ord = c_np[sub_ord]
    u_ord = u_np[sub_ord]
    csum = u_ord.cumsum()
    cut = int(np.searchsorted(csum, need_pad, side="left"))
    chosen_np = np_idxs[: cut + 1]
    q_np = u_ord[: cut + 1].copy()
    prev_sum = float(csum[cut - 1]) if cut > 0 else 0.0
    q_np[-1] = min(float(q_np[-1]), max(0.0, need_pad - prev_sum))

    prof_pos = float(c_vec[pos_mask].dot(u_vec[pos_mask])) if pos_mask.any() else 0.0
    prof = prof_pos + float(q_np.dot(c_ord[: q_np.size]))
    net = prof - fixed_cost
    if net > 0.0:
        x = np.zeros(n_k, dtype=float)
        if pos_mask.any():
            x[pos_mask] = u_vec[pos_mask]
        x[chosen_np] = q_np
        return net, 1.0, x
    return 0.0, 0.0, np.zeros(n_k, dtype=float)


def _project_dual_feasible(
    inst: NetworkInstance,
    pi_a: np.ndarray,
    pi_bs: np.ndarray,
    pi_bh: np.ndarray,
    pi_bf: np.ndarray,
    pi_br: np.ndarray,
    pi_c: np.ndarray,
    lam_hub: np.ndarray,
    probs_override: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enforce exact backward dual-feasibility so all uncoupled scalar/inventory variables have rc <= 0."""
    n_t = len(inst.periods)
    last_t = n_t - 1
    probs = inst.prob if probs_override is None else probs_override
    p = probs[None, None, :]  # (1, 1, S_eff)
    p4 = probs[None, None, None, :]

    # Terminal floors
    pi_a[:, :, last_t, :] = np.maximum(
        pi_a[:, :, last_t, :],
        p * (inst.residual_a[None, :, None] - inst.hold_store[:, None, None]),
    )
    pi_br[:, :, last_t, :] = np.maximum(
        pi_br[:, :, last_t, :],
        p * (0.50 * inst.residual_a[None, :, None] - inst.hold_store[:, None, None]),
    )
    pi_bf[:, :, last_t, :] = np.maximum(
        pi_bf[:, :, last_t, :],
        -p * inst.hold_hub[:, None, None],
    )
    pi_bh[:, :, last_t, :] = np.maximum(
        pi_bh[:, :, last_t, :],
        -p * (inst.hold_hub[:, None, None] + inst.writeoff_b[None, :, None]),
    )
    pi_bs[:, :, last_t, :] = np.maximum(
        pi_bs[:, :, last_t, :],
        -p * (inst.hold_store[:, None, None] + inst.writeoff_b[None, :, None]),
    )
    pi_c[:, :, last_t, :] = np.maximum(
        pi_c[:, :, last_t, :],
        -p * (inst.hold_store[:, None, None] + inst.disposal_cost[None, :, None]),
    )

    # Period-wise backward holding & refurb linking
    for t in range(last_t, -1, -1):
        pi_c[:, :, t, :] = np.maximum(pi_c[:, :, t, :], -p * inst.disposal_cost[None, :, None])
        if t < last_t:
            pi_a[:, :, t, :] = np.maximum(
                pi_a[:, :, t, :], pi_a[:, :, t + 1, :] - p * inst.hold_store[:, None, None]
            )
            pi_br[:, :, t, :] = np.maximum(
                pi_br[:, :, t, :], pi_br[:, :, t + 1, :] - p * inst.hold_store[:, None, None]
            )
            pi_bf[:, :, t, :] = np.maximum(
                pi_bf[:, :, t, :], pi_bf[:, :, t + 1, :] - p * inst.hold_hub[:, None, None]
            )
            pi_bh[:, :, t, :] = np.maximum(
                pi_bh[:, :, t, :],
                np.maximum(
                    pi_bh[:, :, t + 1, :] - p * inst.hold_hub[:, None, None],
                    pi_bf[:, :, t + 1, :]
                    - p * inst.refurb_cost[:, :, None]
                    - lam_hub[:, None, t, :],
                ),
            )
            pi_bs[:, :, t, :] = np.maximum(
                pi_bs[:, :, t, :], pi_bs[:, :, t + 1, :] - p * inst.hold_store[:, None, None]
            )
            pi_c[:, :, t, :] = np.maximum(
                pi_c[:, :, t, :], pi_c[:, :, t + 1, :] - p * inst.hold_store[:, None, None]
            )

    # Demand cap dual gamma >= 0; at t == 0, q_b == 0 is forced by 1-week turnaround lag
    ga = p4 * (inst.price_a[None, :, :, None] - inst.insp_cost[:, None, None, None]) - pi_a
    gamma = np.maximum(0.0, ga)
    if n_t > 1:
        gb = p4 * inst.price_b_store[None, :, 1:, None] - pi_br[:, :, 1:, :]
        gamma[:, :, 1:, :] = np.maximum(gamma[:, :, 1:, :], gb)
    return pi_a, pi_bs, pi_bh, pi_bf, pi_br, pi_c, gamma


def _compute_lagrangian_dual_bound(
    inst: NetworkInstance,
    primal_lb: float,
    z_base_p: np.ndarray,
    z_surge_p: np.ndarray,
    v_sh_p: Dict[Tuple[int, int, int], int],
    n_iters: int = 30,
    fixed_stage1: Optional[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = None,
    cache: Optional[_HeuristicCache] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute a provably valid Lagrangian dual upper bound via equilibrium init + bounded Polyak subgradient.

    Uses 100% supply/capacity-valid per-SKU bounds (never demand-side cutoffs) so the returned
    bound is mathematically guaranteed >= true untightened MILP optimal objective on every instance.

    Returns (best_dual_ub, best_lam_hub_mean, best_lam_out_mean).
    """
    if cache is None:
        cache = _build_heuristic_cache(inst)

    n_i = len(inst.stores)
    n_h = len(inst.hubs)
    n_l = len(inst.outlets)
    n_k = len(inst.skus)
    n_t = len(inst.periods)
    n_s = len(inst.scenarios)
    last_t = n_t - 1
    probs = inst.prob
    p3 = probs[None, None, :]
    p4 = probs[None, None, None, :]

    # Precompute 100% supply/capacity-valid arc upper bounds matching exact_milp.py
    cum_ret_a = np.cumsum(inst.returns_a, axis=2)
    cum_ret_b = np.cumsum(inst.returns_b, axis=2)
    cum_ret_c = np.cumsum(inst.returns_c, axis=2)

    comp_id, comp_nodes = _ss_connected_components(inst)
    n_comp = len(comp_nodes)
    comp_ret_a = np.zeros((n_comp, n_k, n_t, n_s), dtype=float)
    for cid, nodes in comp_nodes.items():
        comp_ret_a[cid] = cum_ret_a[nodes].sum(axis=0)

    cum_ret_b_hub = {
        h: cum_ret_b[inst.in_sh[h]].sum(axis=0) if inst.in_sh[h] else np.zeros((n_k, n_t, n_s))
        for h in inst.hubs
    }

    store_sku_arr = cache.store_sku_arr
    ss_sku_arr = cache.ss_sku_arr
    hub_sku_arr = cache.hub_sku_arr

    ss_bounds: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, float]] = {}
    for (i, j) in inst.edges_ss:
        sks = ss_sku_arr[(i, j)]
        cap_e = float(inst.cap_ss[(i, j)])
        has_in_i = len(inst.in_ss[i]) > 0
        for t in inst.periods:
            for s in inst.scenarios:
                if sks.size == 0:
                    ss_bounds[(i, j, t, s)] = (np.zeros(0), 0.0)
                    continue
                sup = comp_ret_a[comp_id[i], sks, t, s] if has_in_i else cum_ret_a[i, sks, t, s]
                uk = np.minimum(cap_e, sup)
                ss_bounds[(i, j, t, s)] = (uk, min(cap_e, float(uk.sum())))

    sh_bounds: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, float]] = {}
    for (i, h) in inst.edges_sh:
        sks = store_sku_arr[i]
        cap_e = float(inst.cap_sh[(i, h)])
        last_t_dom = (
            float(inst.var_cost_sh[(i, h)])
            > max(0.0, float(inst.hold_store[i]) - float(inst.hold_hub[h])) + 1e-9
            and float(inst.fixed_sh[(i, h)]) >= 0.0
        )
        for t in inst.periods:
            for s in inst.scenarios:
                if t == last_t and last_t_dom:
                    sh_bounds[(i, h, t, s)] = (np.zeros(sks.size), 0.0)
                else:
                    uk = np.minimum(cap_e, cum_ret_b[i, sks, t, s])
                    sh_bounds[(i, h, t, s)] = (uk, min(cap_e, float(uk.sum())))

    hs_bounds: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, float]] = {}
    for (h, i) in inst.edges_hs:
        sks = store_sku_arr[i]
        cap_e = float(inst.cap_hs[(h, i)])
        hub_max_wk = float(inst.hub_base_cap[h] + inst.hub_surge_cap[h])
        for t in inst.periods:
            for s in inst.scenarios:
                if t == 0:
                    hs_bounds[(h, i, t, s)] = (np.zeros(sks.size), 0.0)
                else:
                    uk = np.minimum(cap_e, cum_ret_b_hub[h][sks, t - 1, s])
                    hs_bounds[(h, i, t, s)] = (uk, min(cap_e, float(t) * hub_max_wk, float(uk.sum())))

    sl_bounds: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, float]] = {}
    for (i, l) in inst.edges_sl:
        sks = store_sku_arr[i]
        cap_e = float(inst.cap_sl[(i, l)])
        out_c = float(inst.outlet_cap[l])
        cap_min = min(cap_e, out_c)
        for t in inst.periods:
            for s in inst.scenarios:
                uk = np.minimum(cap_min, cum_ret_c[i, sks, t, s])
                sl_bounds[(i, l, t, s)] = (uk, min(cap_min, float(uk.sum())))

    hl_bounds: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, float]] = {}
    for (h, l) in inst.edges_hl:
        sks = hub_sku_arr[h]
        cap_e = float(inst.cap_hl[(h, l)])
        out_c = float(inst.outlet_cap[l])
        cap_min = min(cap_e, out_c)
        hub_max_wk = float(inst.hub_base_cap[h] + inst.hub_surge_cap[h])
        for t in inst.periods:
            for s in inst.scenarios:
                if t == 0:
                    hl_bounds[(h, l, t, s)] = (np.zeros(sks.size), 0.0)
                else:
                    uk = np.minimum(cap_min, cum_ret_b_hub[h][sks, t - 1, s])
                    hl_bounds[(h, l, t, s)] = (uk, min(cap_min, float(t) * hub_max_wk, float(uk.sum())))

    # ------------------------------------------------------------------
    # Fast scenario-collapsed (S_eff=1) per-(k,t) + zero-arc dual-anchor sweep
    # Prevents surplus double-counting & phantom arc explosions from iter 0 at 1/S cost
    # ------------------------------------------------------------------
    best_out_b = np.where(cache.best_hl_net > -1e8, cache.best_hl_net, 0.0)
    min_hs_arr = cache.min_hs_arr
    mean_out_b_kt = best_out_b.mean(axis=0)
    mean_insp = float(inst.insp_cost.mean())
    span_max = np.maximum(
        0.0,
        np.maximum(
            inst.price_a - mean_insp - inst.residual_a[:, None],
            inst.price_b_store - mean_out_b_kt,
        ),
    )

    pi_c_base_1 = np.maximum(cache.best_sl_net, -inst.disposal_cost[None, :, None])[:, :, :, None]
    exp_ret_a = np.tensordot(inst.returns_a, probs, axes=([3], [0]))  # (I, K, T)
    exp_ret_b = np.tensordot(inst.returns_b, probs, axes=([3], [0]))
    exp_ret_c = np.tensordot(inst.returns_c, probs, axes=([3], [0]))
    exp_dem = np.tensordot(inst.demand, probs, axes=([3], [0]))
    probs_1 = np.array([1.0], dtype=float)

    # Zero-arc-violation per-store Grade A dual shift:
    # |pi_a[j]-pi_a[i]| <= vc_{ij} + fixed_{ij}/cap_{ij} guarantees single-arc SS knapsack rc <= 0
    half_fc_ss = np.full(n_i, 10.0, dtype=float)
    for (i, j) in inst.edges_ss:
        cap_ij = max(1.0, float(inst.cap_ss[(i, j)]))
        vc_eff = float(inst.var_cost_ss[(i, j)]) + float(inst.fixed_ss[(i, j)]) / cap_ij
        h_eff = 0.5 * vc_eff
        if h_eff < half_fc_ss[i]:
            half_fc_ss[i] = h_eff
        if h_eff < half_fc_ss[j]:
            half_fc_ss[j] = h_eff
    if not inst.edges_ss:
        half_fc_ss[:] = 0.0
    sgn_a = np.where(exp_ret_a > exp_dem, -1.0, 1.0) * half_fc_ss[:, None, None]

    unit_base_h = np.array(
        [float(inst.hub_fixed_base[h]) / max(1.0, float(inst.hub_base_cap[h])) for h in inst.hubs]
    )
    unit_surge_h = np.array(
        [float(inst.hub_fixed_surge[h]) / max(1.0, float(inst.hub_surge_cap[h])) for h in inst.hubs]
    )
    unit_h_base = np.maximum(unit_base_h, unit_surge_h)

    def _project_anchor_1(ds_kt: np.ndarray, lh_1: np.ndarray):
        pa_base = inst.price_a[None, :, :] - inst.insp_cost[:, None, None]
        pa = np.minimum(pa_base, pa_base - ds_kt[None, :, :] + sgn_a)[:, :, :, None].copy()
        pbr = np.broadcast_to(
            (inst.price_b_store[None, :, :] - ds_kt[None, :, :])[:, :, :, None],
            (n_i, n_k, n_t, 1),
        ).copy()
        pbf = np.maximum(
            inst.price_b_store[None, :, :] - ds_kt[None, :, :] - min_hs_arr[:, None, None],
            best_out_b,
        )[:, :, :, None].copy()
        pbh = np.full((n_h, n_k, n_t, 1), -1e9, dtype=float)
        pbs = np.full((n_i, n_k, n_t, 1), -1e9, dtype=float)
        pc = pi_c_base_1.copy()
        pa, pbs, pbh, pbf, pbr, pc, gm = _project_dual_feasible(
            inst, pa, pbs, pbh, pbf, pbr, pc, lh_1, probs_override=probs_1
        )
        for (i, h) in inst.edges_sh:
            sks = store_sku_arr[i]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_sh[(i, h)])
            pbs[i, sks, :, 0] = np.maximum(pbs[i, sks, :, 0], pbh[h, sks, :, 0] - vc)
        return _project_dual_feasible(
            inst, pa, pbs, pbh, pbf, pbr, pc, lh_1, probs_override=probs_1
        )

    best_anchor_score = float("inf")
    best_anchor_state = None
    anchor_fracs = (0.0, 0.45, 0.75, 0.90, 1.0)
    for hm in (0.0, 0.85, 0.95, 1.00):
        lh_1 = np.zeros((n_h, n_t, 1), dtype=float)
        if n_t > 1:
            lh_1[:, :last_t, 0] = (unit_h_base * hm)[:, None]
        lh_sum = lh_1[:, :, 0]
        if fixed_stage1 is not None:
            s1_est = float(
                np.sum(
                    fixed_stage1[0] * (-inst.hub_fixed_base[:, None] + inst.hub_base_cap[:, None] * lh_sum)
                    + fixed_stage1[1] * (-inst.hub_fixed_surge[:, None] + inst.hub_surge_cap[:, None] * lh_sum)
                )
            )
        else:
            v10 = -inst.hub_fixed_base[:, None] + inst.hub_base_cap[:, None] * lh_sum
            v11 = v10 - inst.hub_fixed_surge[:, None] + inst.hub_surge_cap[:, None] * lh_sum
            s1_est = float(np.maximum(0.0, np.maximum(v10, v11)).sum())

        score_kt_min = np.full((n_k, n_t), float("inf"), dtype=float)
        best_ds_kt = np.zeros((n_k, n_t), dtype=float)
        for f in anchor_fracs:
            ds_kt = f * span_max
            pa, pbs, pbh, pbf, pbr, pc, gm = _project_anchor_1(ds_kt, lh_1)
            sc_kt = (
                pa[:, :, :, 0] * exp_ret_a
                + pbs[:, :, :, 0] * exp_ret_b
                + pc[:, :, :, 0] * exp_ret_c
                + gm[:, :, :, 0] * exp_dem
            ).sum(axis=0)
            imp = sc_kt < score_kt_min
            score_kt_min = np.where(imp, sc_kt, score_kt_min)
            best_ds_kt = np.where(imp, ds_kt, best_ds_kt)

        # Single exact coupled projection for the per-(k,t) optimal shadow profile
        st_1 = _project_anchor_1(best_ds_kt, lh_1)
        pa, pbs, pbh, pbf, pbr, pc, gm = st_1
        sc_val = (
            float(
                np.sum(pa[:, :, :, 0] * exp_ret_a)
                + np.sum(pbs[:, :, :, 0] * exp_ret_b)
                + np.sum(pc[:, :, :, 0] * exp_ret_c)
                + np.sum(gm[:, :, :, 0] * exp_dem)
            )
            + s1_est
        )
        if sc_val < best_anchor_score:
            best_anchor_score = sc_val
            best_anchor_state = (pa, pbs, pbh, pbf, pbr, pc, gm, lh_1)

    pa1, pbs1, pbh1, pbf1, pbr1, pc1, gm1, lh1 = best_anchor_state
    # Broadcast exact scenario-independent anchor onto (..., S) weighted by probs
    pi_a = (pa1 * p4).copy()
    pi_bs = (pbs1 * p4).copy()
    pi_bh = (pbh1 * p4).copy()
    pi_bf = (pbf1 * p4).copy()
    pi_br = (pbr1 * p4).copy()
    pi_c = (pc1 * p4).copy()
    gamma = (gm1 * p4).copy()
    lam_hub = (lh1 * p3).copy()
    lam_out = np.zeros((n_l, n_t, n_s), dtype=float)

    mu_spot = np.zeros((len(inst.edges_sh), n_t, n_s), dtype=float)
    for e_idx, (i, h) in enumerate(inst.edges_sh):
        for t in range(last_t):
            if v_sh_p.get((i, h, t), 0) == 1:
                mu_spot[e_idx, t, :] = probs * float(inst.spot_cost_sh[(i, h)]) * 0.85

    best_ub = float("inf")
    best_lam_hub = lam_hub.copy()
    best_lam_out = lam_out.copy()
    best_state = None
    spot_upper = np.array(
        [probs * float(inst.spot_cost_sh[e]) for e in inst.edges_sh], dtype=float
    )  # (|E_SH|, S)

    no_improve = 0
    alpha = 0.45
    mom = 0.25
    m_lh = np.zeros_like(lam_hub)
    m_lo = np.zeros_like(lam_out)
    m_ms = np.zeros_like(mu_spot)
    m_pa = np.zeros_like(pi_a)
    m_pbs = np.zeros_like(pi_bs)
    m_pbh = np.zeros_like(pi_bh)
    m_pbf = np.zeros_like(pi_bf)
    m_pbr = np.zeros_like(pi_br)
    m_pc = np.zeros_like(pi_c)

    t_ge1_mask = np.arange(n_t)[None, None, :, None] > 0
    in_sh_arr_map = {h: np.array(inst.in_sh[h], dtype=int) for h in inst.hubs if inst.in_sh[h]}
    inv_k_sh = 1.0 / max(1, inst.config.k_store_hubs)

    for it in range(max(1, n_iters)):
        # 1. Constant dual contribution from supply, demand, and outlet caps
        const_val = float(
            np.sum(pi_a * inst.returns_a)
            + np.sum(pi_bs * inst.returns_b)
            + np.sum(pi_c * inst.returns_c)
            + np.sum(gamma * inst.demand)
            + np.sum(lam_out * inst.outlet_cap[:, None, None])
        )

        # 2. Exact Stage-1 subproblem
        s1_val = 0.0
        z_base_d = np.zeros((n_h, n_t), dtype=float)
        z_surge_d = np.zeros((n_h, n_t), dtype=float)
        lam_hub_sum_s = lam_hub.sum(axis=2)  # (H, T)
        if fixed_stage1 is not None:
            z_base_d = fixed_stage1[0].copy()
            z_surge_d = fixed_stage1[1].copy()
            s1_val += float(
                np.sum(
                    z_base_d * (-inst.hub_fixed_base[:, None] + inst.hub_base_cap[:, None] * lam_hub_sum_s)
                    + z_surge_d * (-inst.hub_fixed_surge[:, None] + inst.hub_surge_cap[:, None] * lam_hub_sum_s)
                )
            )
        else:
            for h in inst.hubs:
                cb, cs = float(inst.hub_base_cap[h]), float(inst.hub_surge_cap[h])
                fb, fs = float(inst.hub_fixed_base[h]), float(inst.hub_fixed_surge[h])
                for t in range(n_t):
                    lh = float(lam_hub_sum_s[h, t])
                    v10 = -fb + cb * lh
                    v11 = v10 - fs + cs * lh
                    if v11 >= v10 and v11 > 0.0:
                        z_base_d[h, t] = 1.0
                        z_surge_d[h, t] = 1.0
                        s1_val += v11
                    elif v10 > 0.0:
                        z_base_d[h, t] = 1.0
                        s1_val += v10

        v_sh_d = np.zeros((len(inst.edges_sh), n_t), dtype=float)
        mu_sum_s = mu_spot.sum(axis=2)  # (|E_SH|, T)
        for e_idx, (i, h) in enumerate(inst.edges_sh):
            rc_v = float(inst.res_cost_sh[(i, h)])
            if fixed_stage1 is not None:
                for t in range(n_t):
                    val = float(fixed_stage1[2].get((i, h, t), 0))
                    v_sh_d[e_idx, t] = val
                    s1_val += val * (-rc_v + float(mu_sum_s[e_idx, t]))
            else:
                for t in range(n_t):
                    gain = -rc_v + float(mu_sum_s[e_idx, t])
                    if gain > 0.0:
                        v_sh_d[e_idx, t] = 1.0
                        s1_val += gain

        # 3. Exact single-arc 0-1 minimum-batch knapsacks & subgradient accumulation
        arc_val = 0.0
        inflow_a = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
        outflow_a = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
        outflow_bs = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
        inflow_bh = np.zeros((n_h, n_k, n_t, n_s), dtype=float)
        outflow_bf = np.zeros((n_h, n_k, n_t, n_s), dtype=float)
        inflow_br = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
        outflow_c = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
        out_used = np.zeros((n_l, n_t, n_s), dtype=float)
        y_sh_d = np.zeros((len(inst.edges_sh), n_t, n_s), dtype=float)

        min_b_ss = inst.min_batch_ss
        min_b_sh = inst.min_batch_sh
        min_b_hs = inst.min_batch_hs
        min_b_sl = inst.min_batch_sl
        min_b_hl = inst.min_batch_hl

        for (i, j) in inst.edges_ss:
            sks = ss_sku_arr[(i, j)]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_ss[(i, j)])
            fc = float(inst.fixed_ss[(i, j)])
            for t in inst.periods:
                for s in inst.scenarios:
                    uk, cap_m = ss_bounds[(i, j, t, s)]
                    if cap_m < min_b_ss - 1e-9:
                        continue
                    ps = probs[s]
                    c_vec = pi_a[j, sks, t, s] - pi_a[i, sks, t, s] - ps * vc
                    if float(c_vec.max()) <= 0.0:
                        continue
                    val, _, x_vec = _solve_arc_knapsack(c_vec, uk, cap_m, min_b_ss, ps * fc)
                    if val > 0.0:
                        arc_val += val
                        outflow_a[i, sks, t, s] += x_vec
                        inflow_a[j, sks, t, s] += x_vec

        for e_idx, (i, h) in enumerate(inst.edges_sh):
            sks = store_sku_arr[i]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_sh[(i, h)])
            fc = float(inst.fixed_sh[(i, h)])
            for t in inst.periods:
                for s in inst.scenarios:
                    uk, cap_m = sh_bounds[(i, h, t, s)]
                    if cap_m < min_b_sh - 1e-9:
                        continue
                    ps = probs[s]
                    c_vec = pi_bh[h, sks, t, s] - pi_bs[i, sks, t, s] - ps * vc
                    if float(c_vec.max()) <= 0.0:
                        continue
                    f_eff = ps * fc + float(mu_spot[e_idx, t, s])
                    val, y_val, x_vec = _solve_arc_knapsack(c_vec, uk, cap_m, min_b_sh, f_eff)
                    if val > 0.0:
                        arc_val += val
                        y_sh_d[e_idx, t, s] = y_val
                        outflow_bs[i, sks, t, s] += x_vec
                        inflow_bh[h, sks, t, s] += x_vec

        for (h, i) in inst.edges_hs:
            sks = store_sku_arr[i]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_hs[(h, i)])
            fc = float(inst.fixed_hs[(h, i)])
            for t in range(1, n_t):
                for s in inst.scenarios:
                    uk, cap_m = hs_bounds[(h, i, t, s)]
                    if cap_m < min_b_hs - 1e-9:
                        continue
                    ps = probs[s]
                    c_vec = pi_br[i, sks, t, s] - pi_bf[h, sks, t, s] - ps * vc
                    if float(c_vec.max()) <= 0.0:
                        continue
                    val, _, x_vec = _solve_arc_knapsack(c_vec, uk, cap_m, min_b_hs, ps * fc)
                    if val > 0.0:
                        arc_val += val
                        outflow_bf[h, sks, t, s] += x_vec
                        inflow_br[i, sks, t, s] += x_vec

        for (i, l) in inst.edges_sl:
            sks = store_sku_arr[i]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_sl[(i, l)])
            fc = float(inst.fixed_sl[(i, l)])
            for t in inst.periods:
                for s in inst.scenarios:
                    uk, cap_m = sl_bounds[(i, l, t, s)]
                    if cap_m < min_b_sl - 1e-9:
                        continue
                    ps = probs[s]
                    c_vec = ps * (inst.salvage_c[sks, l, t] - vc) - pi_c[i, sks, t, s] - lam_out[l, t, s]
                    if float(c_vec.max()) <= 0.0:
                        continue
                    val, _, x_vec = _solve_arc_knapsack(c_vec, uk, cap_m, min_b_sl, ps * fc)
                    if val > 0.0:
                        arc_val += val
                        outflow_c[i, sks, t, s] += x_vec
                        out_used[l, t, s] += float(x_vec.sum())

        for (h, l) in inst.edges_hl:
            sks = hub_sku_arr[h]
            if sks.size == 0:
                continue
            vc = float(inst.var_cost_hl[(h, l)])
            fc = float(inst.fixed_hl[(h, l)])
            for t in range(1, n_t):
                for s in inst.scenarios:
                    uk, cap_m = hl_bounds[(h, l, t, s)]
                    if cap_m < min_b_hl - 1e-9:
                        continue
                    ps = probs[s]
                    c_vec = ps * (inst.price_b_outlet[sks, l, t] - vc) - pi_bf[h, sks, t, s] - lam_out[l, t, s]
                    if float(c_vec.max()) <= 0.0:
                        continue
                    val, _, x_vec = _solve_arc_knapsack(c_vec, uk, cap_m, min_b_hl, ps * fc)
                    if val > 0.0:
                        arc_val += val
                        outflow_bf[h, sks, t, s] += x_vec
                        out_used[l, t, s] += float(x_vec.sum())

        lag_obj = const_val + s1_val + arc_val
        if lag_obj < best_ub - 1e-6:
            best_ub = lag_obj
            best_lam_hub = lam_hub.copy()
            best_lam_out = lam_out.copy()
            best_state = (
                pi_a.copy(),
                pi_bs.copy(),
                pi_bh.copy(),
                pi_bf.copy(),
                pi_br.copy(),
                pi_c.copy(),
                lam_hub.copy(),
                lam_out.copy(),
                mu_spot.copy(),
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 4:
                alpha *= 0.50
                no_improve = 0
                if best_state is not None:
                    (
                        pi_a,
                        pi_bs,
                        pi_bh,
                        pi_bf,
                        pi_br,
                        pi_c,
                        lam_hub,
                        lam_out,
                        mu_spot,
                    ) = [arr.copy() for arr in best_state]
                    m_lh.fill(0.0)
                    m_lo.fill(0.0)
                    m_ms.fill(0.0)
                    m_pa.fill(0.0)
                    m_pbs.fill(0.0)
                    m_pbh.fill(0.0)
                    m_pbf.fill(0.0)
                    m_pbr.fill(0.0)
                    m_pc.fill(0.0)

        if it == n_iters - 1 or alpha < 0.025:
            break

        # 4. Compute active-face subgradients including d(gamma)/d(pi) and inventory carryover
        rc_qa = p4 * (inst.price_a[None, :, :, None] - inst.insp_cost[:, None, None, None]) - pi_a - gamma
        rc_qb = p4 * inst.price_b_store[None, :, :, None] - pi_br - gamma
        qa_bind = (gamma > 1e-9) & (rc_qa >= -1e-6)
        qb_bind = (gamma > 1e-9) & (rc_qb >= -1e-6) & t_ge1_mask

        qa_sub = np.where(
            qa_bind,
            inst.demand,
            np.where(rc_qa >= -1e-6, np.minimum(inst.demand, inst.returns_a + inflow_a), 0.0),
        )
        qb_sub = np.where(
            qb_bind & (~qa_bind),
            inst.demand,
            np.where(
                (rc_qb >= -1e-6) & t_ge1_mask,
                np.minimum(np.maximum(0.0, inst.demand - qa_sub), inflow_br),
                0.0,
            ),
        )

        w_sub = np.zeros((n_h, n_k, n_t, n_s), dtype=float)
        for t in range(last_t):
            rc_w = (
                pi_bf[:, :, t + 1, :]
                - p3 * inst.refurb_cost[:, :, None]
                - lam_hub[:, None, t, :]
                - pi_bh[:, :, t, :]
            )
            hub_demand_sig = np.maximum(inflow_bh[:, :, t, :], 0.0)
            for h, nbrs in in_sh_arr_map.items():
                sh_sig = inst.returns_b[nbrs, :, t, :].sum(axis=0) * inv_k_sh
                hub_demand_sig[h] = np.maximum(hub_demand_sig[h], sh_sig)
            w_sub[:, :, t, :] = np.where(rc_w >= -1e-6, hub_demand_sig, 0.0)

        u_disp_sub = np.where(
            pi_c <= -p4 * inst.disposal_cost[None, :, None, None] + 1e-6,
            np.maximum(0.0, inst.returns_c - outflow_c),
            0.0,
        )

        cap_avail_d = (
            z_base_d[:, :, None] * inst.hub_base_cap[:, None, None]
            + z_surge_d[:, :, None] * inst.hub_surge_cap[:, None, None]
        )
        g_lam_hub = cap_avail_d - w_sub.sum(axis=1)
        g_lam_hub[:, last_t, :] = 0.0
        g_lam_out = inst.outlet_cap[:, None, None] - out_used
        g_mu_spot = v_sh_d[:, :, None] - y_sh_d

        g_pi_a = inst.returns_a + inflow_a - outflow_a - qa_sub
        g_pi_bs = inst.returns_b - outflow_bs
        g_pi_bh = inflow_bh - w_sub
        g_pi_bf = np.zeros((n_h, n_k, n_t, n_s), dtype=float)
        if n_t > 1:
            g_pi_bf[:, :, 1:, :] = w_sub[:, :, :-1, :] - outflow_bf[:, :, 1:, :]
        g_pi_br = inflow_br - qb_sub
        g_pi_c = inst.returns_c - outflow_c - u_disp_sub

        # Direction-preserving momentum + Polyak step with per-unit economic step caps
        # (prevents RMSProp sign-blowup that explodes phantom single-arc knapsacks on iter 1)
        m_lh = mom * m_lh + (1.0 - mom) * g_lam_hub
        m_lo = mom * m_lo + (1.0 - mom) * g_lam_out
        m_ms = mom * m_ms + (1.0 - mom) * g_mu_spot
        m_pa = mom * m_pa + (1.0 - mom) * g_pi_a
        m_pbs = mom * m_pbs + (1.0 - mom) * g_pi_bs
        m_pbh = mom * m_pbh + (1.0 - mom) * g_pi_bh
        m_pbf = mom * m_pbf + (1.0 - mom) * g_pi_bf
        m_pbr = mom * m_pbr + (1.0 - mom) * g_pi_br
        m_pc = mom * m_pc + (1.0 - mom) * g_pi_c

        gap = max(1.0, best_ub - primal_lb) if np.isfinite(primal_lb) else max(1.0, 0.15 * abs(best_ub))

        def _block_step(d: np.ndarray, max_unit_step: float) -> float:
            max_abs = float(np.max(np.abs(d)))
            if max_abs <= 1e-12:
                return 0.0
            norm_sq = float(np.sum(d * d))
            polyak = alpha * gap / max(1.0, norm_sq)
            cap_step = (alpha * max_unit_step) / max_abs
            return min(polyak, cap_step)

        s_lh = _block_step(m_lh, 1.80)
        s_lo = _block_step(m_lo, 1.20)
        s_ms = _block_step(m_ms, 3.50)

        pi_max_abs = max(
            float(np.max(np.abs(arr))) for arr in (m_pa, m_pbs, m_pbh, m_pbf, m_pbr, m_pc)
        )
        if pi_max_abs > 1e-12:
            pi_norm_sq = (
                float(np.sum(m_pa * m_pa))
                + float(np.sum(m_pbs * m_pbs))
                + float(np.sum(m_pbh * m_pbh))
                + float(np.sum(m_pbf * m_pbf))
                + float(np.sum(m_pbr * m_pbr))
                + float(np.sum(m_pc * m_pc))
            )
            s_pi = min(alpha * gap / max(1.0, pi_norm_sq), (alpha * 0.40) / pi_max_abs)
        else:
            s_pi = 0.0

        lam_hub = np.maximum(0.0, lam_hub - (s_lh * p3) * m_lh)
        lam_hub[:, last_t, :] = 0.0
        lam_out = np.maximum(0.0, lam_out - (s_lo * p3) * m_lo)
        mu_spot = np.clip(mu_spot - (s_ms * p3) * m_ms, 0.0, spot_upper[:, None, :])

        if s_pi > 0.0:
            sp4 = s_pi * p4
            pi_a = pi_a - sp4 * m_pa
            pi_bs = pi_bs - sp4 * m_pbs
            pi_bh = pi_bh - sp4 * m_pbh
            pi_bf = pi_bf - sp4 * m_pbf
            pi_br = pi_br - sp4 * m_pbr
            pi_c = pi_c - sp4 * m_pc

        pi_a, pi_bs, pi_bh, pi_bf, pi_br, pi_c, gamma = _project_dual_feasible(
            inst, pi_a, pi_bs, pi_bh, pi_bf, pi_br, pi_c, lam_hub
        )

    return best_ub, np.mean(best_lam_hub, axis=2), np.mean(best_lam_out, axis=2)


def build_expected_value_instance(inst: NetworkInstance) -> NetworkInstance:
    """Collapse a multi-scenario NetworkInstance to its probability-weighted mean scenario."""
    if len(inst.scenarios) == 1:
        return inst
    probs = inst.prob
    exp_d = np.tensordot(inst.demand, probs, axes=([3], [0]))[:, :, :, None]
    exp_a = np.tensordot(inst.returns_a, probs, axes=([3], [0]))[:, :, :, None]
    exp_b = np.tensordot(inst.returns_b, probs, axes=([3], [0]))[:, :, :, None]
    exp_c = np.tensordot(inst.returns_c, probs, axes=([3], [0]))[:, :, :, None]
    return replace(
        inst,
        scenarios=[0],
        scenario_labels=["Expected Mean"],
        prob=np.array([1.0], dtype=float),
        demand=exp_d,
        returns_a=exp_a,
        returns_b=exp_b,
        returns_c=exp_c,
    )


def solve_heuristic(
    inst: NetworkInstance,
    lagrangian_iters: int = 25,
    collect_primal: bool = False,
    fixed_stage1: Optional[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = None,
) -> SolverResult:
    """Solve using Lagrangian Dual Bounds + Rolling-Horizon Primal Repair & Stage-1 Local Search."""
    t0 = time.perf_counter()

    n_h = len(inst.hubs)
    n_t = len(inst.periods)
    last_t = n_t - 1
    cache = _build_heuristic_cache(inst)

    # 1. Stage-1 initial commitments & local search for primal solution
    if fixed_stage1 is not None:
        z_base = fixed_stage1[0].copy()
        z_surge = fixed_stage1[1].copy()
        v_sh = dict(fixed_stage1[2])
        best_obj, s1_cost, sc_outs = _evaluate_stage1_primal(
            inst, z_base, z_surge, v_sh, cache=cache
        )
    else:
        init_zb, init_zs, init_v = _select_stage1_commitments(inst)
        best_obj, s1_cost, z_base, z_surge, v_sh, sc_outs = _optimize_stage1_local_search(
            inst, init_zb, init_zs, init_v, cache=cache
        )
        # In stochastic mode, also seed with EV + structural surge-quantile hedges
        if len(inst.scenarios) > 1:
            extra_seeds: List[Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], int]]] = []

            ev_inst = build_expected_value_instance(inst)
            ev_cache = _build_heuristic_cache(ev_inst)
            ev_zb0, ev_zs0, ev_v0 = _select_stage1_commitments(ev_inst)
            _, _, ev_zb, ev_zs, ev_v, _ = _optimize_stage1_local_search(
                ev_inst, ev_zb0, ev_zs0, ev_v0, max_shift_evals=6, cache=ev_cache
            )
            extra_seeds.append((ev_zb, ev_zs, ev_v))

            # Conservative all-surge-off seed (avoids over-buying overtime on smooth quantiles)
            extra_seeds.append((z_base.copy(), np.zeros_like(z_surge), dict(v_sh)))

            # Upper-quantile (p75) surge hedge dimensioned against post-promo spike load
            primary_hub = {i: inst.out_sh[i][0] for i in inst.stores}
            load_ht_s = np.zeros((n_h, n_t, len(inst.scenarios)), dtype=float)
            for i in inst.stores:
                h0 = primary_hub[i]
                load_ht_s[h0] += inst.returns_b[i, inst.store_skus[i], :, :].sum(axis=0)
            q75_load = np.quantile(load_ht_s, 0.75, axis=2)
            zs_q75 = np.zeros_like(z_surge)
            for h in inst.hubs:
                for t in range(last_t):
                    if z_base[h, t] > 0.5 and q75_load[h, t] > float(inst.hub_base_cap[h]) + 0.25 * float(inst.hub_surge_cap[h]):
                        zs_q75[h, t] = 1.0
            extra_seeds.append((z_base.copy(), zs_q75, dict(v_sh)))

            seen_stage1 = {(z_base.tobytes(), z_surge.tobytes())}
            best_seed = None
            for cand_zb, cand_zs, cand_v in extra_seeds:
                key = (cand_zb.tobytes(), cand_zs.tobytes())
                if key in seen_stage1 and cand_v == v_sh:
                    continue
                seen_stage1.add(key)
                obj_c, s1_c, outs_c = _evaluate_stage1_primal(
                    inst, cand_zb, cand_zs, cand_v, cache=cache
                )
                if obj_c > best_obj + 1e-6:
                    best_obj, s1_cost, z_base, z_surge, v_sh, sc_outs = (
                        obj_c,
                        s1_c,
                        cand_zb,
                        cand_zs,
                        cand_v,
                        outs_c,
                    )
                    best_seed = (cand_zb, cand_zs, cand_v)

            if best_seed is not None:
                obj_ls, s1_ls, zb_ls, zs_ls, v_ls, outs_ls = _optimize_stage1_local_search(
                    inst, z_base, z_surge, v_sh, max_shift_evals=6, cache=cache
                )
                if obj_ls > best_obj + 1e-6:
                    best_obj, s1_cost, z_base, z_surge, v_sh, sc_outs = (
                        obj_ls,
                        s1_ls,
                        zb_ls,
                        zs_ls,
                        v_ls,
                        outs_ls,
                    )

    # 2. Compute provably valid Lagrangian Dual Upper Bound & congestion multipliers
    if lagrangian_iters <= 0:
        dual_ub = float("inf")
        lam_hub_mean = np.zeros((n_h, n_t), dtype=float)
        lam_out_mean = np.zeros((len(inst.outlets), n_t), dtype=float)
    else:
        eff_lag_iters = (
            min(lagrangian_iters, 16)
            if len(inst.stores) * len(inst.scenarios) > 400
            else min(lagrangian_iters, 25)
        )
        dual_ub, lam_hub_mean, lam_out_mean = _compute_lagrangian_dual_bound(
            inst,
            primal_lb=best_obj,
            z_base_p=z_base,
            z_surge_p=z_surge,
            v_sh_p=v_sh,
            n_iters=eff_lag_iters,
            fixed_stage1=fixed_stage1,
            cache=cache,
        )

    # 3. Primal repair pass guided by Lagrangian hub & outlet shadow prices
    dual_hub_guide = np.clip(lam_hub_mean / np.maximum(1e-6, float(np.mean(inst.prob))), 0.0, 12.0)
    dual_out_guide = np.clip(lam_out_mean / np.maximum(1e-6, float(np.mean(inst.prob))), 0.0, 8.0)

    used_dual_guide = False
    if lagrangian_iters > 0:
        if fixed_stage1 is None:
            zb_g, zs_g, v_g = _select_stage1_commitments(inst, dual_hub=dual_hub_guide)
            if not (np.array_equal(zb_g, z_base) and np.array_equal(zs_g, z_surge)):
                obj_g, s1_g, zb_g, zs_g, v_g, _ = _optimize_stage1_local_search(
                    inst, zb_g, zs_g, v_g, max_shift_evals=6, cache=cache
                )
                if obj_g > best_obj + 1e-6:
                    best_obj, s1_cost, z_base, z_surge, v_sh = obj_g, s1_g, zb_g, zs_g, v_g
        obj_r, s1_r, _ = _evaluate_stage1_primal(
            inst, z_base, z_surge, v_sh, dual_hub=dual_hub_guide, dual_out=dual_out_guide, cache=cache
        )
        if obj_r > best_obj + 1e-6:
            best_obj, s1_cost = obj_r, s1_r
            used_dual_guide = True

    # 4. Final detail/primal collection pass on winning configuration ONLY
    final_obj, final_s1, sc_outs = _evaluate_stage1_primal(
        inst,
        z_base,
        z_surge,
        v_sh,
        dual_hub=dual_hub_guide if used_dual_guide else None,
        dual_out=dual_out_guide if used_dual_guide else None,
        collect_details=True,
        collect_primal=collect_primal,
        cache=cache,
    )

    solve_time = time.perf_counter() - t0

    bd = FlowBreakdown(stage1_fixed_cost=final_s1, net_profit=final_obj)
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
        for t in range(n_t)
    ]

    edge_ss = {e: 0.0 for e in inst.edges_ss}
    edge_sh = {e: 0.0 for e in inst.edges_sh}
    edge_hs = {e: 0.0 for e in inst.edges_hs}
    edge_sl = {e: 0.0 for e in inst.edges_sl}
    edge_hl = {e: 0.0 for e in inst.edges_hl}

    for s, out in zip(inst.scenarios, sc_outs):
        ps = float(inst.prob[s])
        bd.grade_a_local_units += ps * out["qa_tot"]
        bd.grade_a_transshipped_units += ps * out["xss_tot"]
        bd.grade_b_to_hub_units += ps * out["xsh_tot"]
        bd.grade_b_refurbished_units += ps * out["wref_tot"]
        bd.grade_b_to_store_units += ps * out["xhs_tot"]
        bd.grade_b_sold_units += ps * out["qb_tot"]
        bd.grade_b_to_outlet_units += ps * out["xhl_tot"]
        bd.grade_c_liquidated_units += ps * out["xsl_tot"]
        bd.grade_c_disposed_units += ps * out["udisp_tot"]
        bd.total_carbon_kg += ps * out["carbon_kg"]

        bd.revenue_total += ps * out["rev"]
        bd.transport_carbon_cost += ps * out["tc_cost"]
        bd.dispatch_spot_cost += ps * out["disp_spot_cost"]
        bd.refurb_insp_cost += ps * out["ref_insp_cost"]
        bd.holding_disposal_writeoff_cost += ps * out["hold_disp_wo_cost"]

        hub_tp += ps * out["hub_tp"]
        for t in range(n_t):
            for key in (
                "grade_a_local",
                "grade_a_transshipped",
                "grade_b_refurbished",
                "grade_c_liquidated",
                "grade_c_disposed",
            ):
                period_rows[t][key] += ps * out["period_rows"][t][key]

        for e, v in out["edge_ss_vol"].items():
            edge_ss[e] += ps * v
        for e, v in out["edge_sh_vol"].items():
            edge_sh[e] += ps * v
        for e, v in out["edge_hs_vol"].items():
            edge_hs[e] += ps * v
        for e, v in out["edge_sl_vol"].items():
            edge_sl[e] += ps * v
        for e, v in out["edge_hl_vol"].items():
            edge_hl[e] += ps * v

    active_cap = float(
        np.sum(z_base * inst.hub_base_cap[:, None] + z_surge * inst.hub_surge_cap[:, None])
    )
    bd.hub_utilization_pct = 100.0 * float(np.sum(hub_tp)) / active_cap if active_cap > 0 else 0.0

    primal_solution: Optional[Dict[str, Any]] = None
    if collect_primal:
        primal_solution = {
            "z_base": {(h, t): float(z_base[h, t]) for h in inst.hubs for t in inst.periods},
            "z_surge": {(h, t): float(z_surge[h, t]) for h in inst.hubs for t in inst.periods},
            "v_sh": {(i, h, t): float(v_sh.get((i, h, t), 0)) for (i, h) in inst.edges_sh for t in inst.periods},
            "y_ss": {},
            "y_sh": {},
            "s_sh": {},
            "y_hs": {},
            "y_sl": {},
            "y_hl": {},
            "x_ss": {},
            "x_sh": {},
            "x_hs": {},
            "x_sl": {},
            "x_hl": {},
            "q_a": {},
            "q_b": {},
            "u_disp": {},
            "w_ref": {},
            "I_a": {},
            "I_b_store": {},
            "I_b_ret": {},
            "I_c": {},
            "I_b_hub": {},
            "I_b_fin": {},
        }
        for s, out in zip(inst.scenarios, sc_outs):
            psc = out["primal_sc"]
            for name in ("y_ss", "y_sh", "s_sh", "y_hs", "y_sl", "y_hl"):
                for (u, v, t), val in psc[name].items():
                    primal_solution[name][(u, v, t, s)] = val
            for name in ("x_ss", "x_sh", "x_hs", "x_sl", "x_hl"):
                for (u, v, k, t), val in psc[name].items():
                    primal_solution[name][(u, v, k, t, s)] = val
            for i in inst.stores:
                for k in inst.store_skus[i]:
                    for t in inst.periods:
                        idx = (i, k, t, s)
                        primal_solution["q_a"][idx] = float(psc["q_a"][i, k, t])
                        primal_solution["q_b"][idx] = float(psc["q_b"][i, k, t])
                        primal_solution["u_disp"][idx] = float(psc["u_disp"][i, k, t])
                        primal_solution["I_a"][idx] = float(psc["I_a"][i, k, t])
                        primal_solution["I_b_store"][idx] = float(psc["I_b_store"][i, k, t])
                        primal_solution["I_b_ret"][idx] = float(psc["I_b_ret"][i, k, t])
                        primal_solution["I_c"][idx] = float(psc["I_c"][i, k, t])
            for h in inst.hubs:
                for k in inst.hub_skus[h]:
                    for t in inst.periods:
                        idx = (h, k, t, s)
                        primal_solution["w_ref"][idx] = float(psc["w_ref"][h, k, t])
                        primal_solution["I_b_hub"][idx] = float(psc["I_b_hub"][h, k, t])
                        primal_solution["I_b_fin"][idx] = float(psc["I_b_fin"][h, k, t])

    dual_ub_val = float(dual_ub) if np.isfinite(dual_ub) else None
    gap_pct = compute_rel_gap_pct(final_obj, dual_ub_val)

    return SolverResult(
        solver_name="Lagrangian Dual & Rolling-Horizon Heuristic",
        status="feasible",
        objective=float(final_obj),
        best_bound=dual_ub_val,
        mip_gap_pct=gap_pct,
        solve_time=solve_time,
        build_time=0.0,
        solver_time=solve_time,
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
        primal_solution=primal_solution,
    )
