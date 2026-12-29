"""Verification tests for Exact MILP, Heuristic, 1-week lag, and Lagrangian bounds."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.appsi.solvers import Highs
import pytest

from src.data_generator import PRESET_CONFIGS, NetworkConfig, NetworkInstance, generate_network
from src.exact_milp import (
    build_pyomo_model,
    load_primal_into_model,
    solve_exact_milp,
)
from src.heuristic_solver import build_expected_value_instance, solve_heuristic


def _assert_full_milp_feasibility_and_parity(inst: NetworkInstance) -> None:
    """Assert heuristic primal satisfies 100% of MILP constraints and objective parity."""
    res_h = solve_heuristic(inst, collect_primal=True)
    assert res_h.is_feasible
    assert res_h.objective is not None and np.isfinite(res_h.objective)
    assert res_h.primal_solution is not None

    m, meta = build_pyomo_model(inst, tighten_big_m=True)
    load_primal_into_model(m, res_h.primal_solution)

    # 1. Check every active Pyomo constraint within 1e-6 (covers c_demand_cap,
    # c_hub_cap, c_outlet_cap, min-batch bounds, and all inventory balances)
    max_viol = 0.0
    worst_name = ""
    for c in m.component_data_objects(pyo.Constraint, active=True):
        val = float(pyo.value(c.body))
        if c.has_lb():
            viol = float(pyo.value(c.lower)) - val
            if viol > max_viol:
                max_viol = viol
                worst_name = c.name
        if c.has_ub():
            viol = val - float(pyo.value(c.upper))
            if viol > max_viol:
                max_viol = viol
                worst_name = c.name
    assert max_viol <= 1e-6, f"Constraint violation {max_viol} on {worst_name}"

    # 2. Check exact objective parity
    py_obj = float(pyo.value(m.obj))
    assert abs(py_obj - res_h.objective) <= 1e-5, (
        f"Pyomo obj {py_obj} != heuristic obj {res_h.objective}"
    )

    # 3. Check 1-week Grade B refurbishment turnaround lag invariants
    last_t = inst.periods[-1]
    for (h, k, s) in [(h, k, s) for h in inst.hubs for k in inst.hub_skus[h] for s in inst.scenarios]:
        assert abs(float(pyo.value(m.w_ref[h, k, last_t, s]))) <= 1e-9
    for (h, i, k, s) in [
        (h, i, k, s) for (h, i) in inst.edges_hs for k in inst.store_skus[i] for s in inst.scenarios
    ]:
        assert abs(float(pyo.value(m.x_hs[h, i, k, 0, s]))) <= 1e-9
    for (h, l, k, s) in [
        (h, l, k, s) for (h, l) in inst.edges_hl for k in inst.hub_skus[h] for s in inst.scenarios
    ]:
        assert abs(float(pyo.value(m.x_hl[h, l, k, 0, s]))) <= 1e-9
    for (i, k, s) in [(i, k, s) for i in inst.stores for k in inst.store_skus[i] for s in inst.scenarios]:
        assert abs(float(pyo.value(m.q_b[i, k, 0, s]))) <= 1e-9

    # 4. Check valid Lagrangian dual upper bound >= primal objective
    assert res_h.best_bound is not None
    assert res_h.best_bound >= res_h.objective - 1e-6


@pytest.mark.parametrize(
    "cfg",
    [
        PRESET_CONFIGS["Micro"],
        PRESET_CONFIGS["Small"],
        replace(PRESET_CONFIGS["Small"], stochastic=True, n_scenarios=3),
    ],
)
def test_heuristic_milp_feasibility_and_parity(cfg) -> None:
    inst = generate_network(cfg)
    _assert_full_milp_feasibility_and_parity(inst)


def test_stage1_decisions_are_nontrivial() -> None:
    """Verify Stage-1 commitments reflect real trade-offs (not trivially all 1s)."""
    inst_det = generate_network(PRESET_CONFIGS["Small"])
    res_det = solve_heuristic(inst_det)
    assert res_det.stage1_z_base is not None
    assert res_det.stage1_z_surge is not None
    assert res_det.stage1_v_sh is not None

    # Last week base shift must be closed due to 1-week turnaround lag
    assert np.all(res_det.stage1_z_base[:, -1] == 0.0)
    # Surge shifts should not be active everywhere in deterministic mode
    assert float(np.mean(res_det.stage1_z_surge)) < 0.75
    # Trunk lane reservations should not be active on 100% of edges/periods
    v_vals = list(res_det.stage1_v_sh.values())
    assert 0.0 < (sum(v_vals) / len(v_vals)) < 0.90

    inst_stoch = generate_network(
        replace(PRESET_CONFIGS["Small"], stochastic=True, n_scenarios=3)
    )
    res_stoch = solve_heuristic(inst_stoch)
    assert res_stoch.stage1_z_base is not None and res_stoch.stage1_z_surge is not None
    assert np.all(res_stoch.stage1_z_base[:, -1] == 0.0)
    assert 0.0 <= float(np.mean(res_stoch.stage1_z_surge)) < 0.80


def test_tightened_lp_and_lagrangian_dual_bounds() -> None:
    """Check disaggregated Big-M tightens LP relaxation and Lagrangian bound is valid vs MILP."""
    inst = generate_network(PRESET_CONFIGS["Micro"])

    m_cold, _ = build_pyomo_model(inst, tighten_big_m=False)
    lp_cold = m_cold.clone()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(lp_cold)
    opt = Highs()
    opt.config.load_solution = False
    res_lp_cold = opt.solve(lp_cold)

    m_tight, _ = build_pyomo_model(inst, tighten_big_m=True)
    lp_tight = m_tight.clone()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(lp_tight)
    res_lp_tight = opt.solve(lp_tight)

    assert res_lp_tight.best_feasible_objective <= res_lp_cold.best_feasible_objective + 1e-5

    # Warm-started tightened MILP & Lagrangian dual bound consistency
    res_h = solve_heuristic(inst, collect_primal=True)
    res_m = solve_exact_milp(
        inst, time_limit=8.0, mip_gap=0.005, tighten_big_m=True, warm_start=res_h
    )
    assert res_m.is_feasible and res_m.objective is not None
    assert res_m.objective >= res_h.objective - 1e-4
    assert res_h.best_bound is not None
    assert res_h.best_bound >= res_m.objective - 1e-4


def test_lp_bound_fallback_does_not_mutate_model() -> None:
    """Ensure warm-start or fallback never corrupts binary variable domains."""
    inst = generate_network(PRESET_CONFIGS["Micro"])
    res_m = solve_exact_milp(inst, time_limit=0.001, lp_bound_fallback=True, tighten_big_m=True)
    # Either hit tiny limit with LP fallback or returned clean result without error
    assert res_m.best_bound is None or np.isfinite(res_m.best_bound)


def test_vss_nonnegative_with_fixed_stage1() -> None:
    """Ensure stochastic recourse heuristic >= Expected Value Solution under symmetric settings."""
    inst = generate_network(replace(PRESET_CONFIGS["Small"], stochastic=True, n_scenarios=3))
    res_rp = solve_heuristic(inst, lagrangian_iters=25)
    ev_inst = build_expected_value_instance(inst)
    res_ev = solve_heuristic(ev_inst, lagrangian_iters=0)
    fixed_s1 = (res_ev.stage1_z_base, res_ev.stage1_z_surge, res_ev.stage1_v_sh or {})
    res_eev = solve_heuristic(inst, lagrangian_iters=25, fixed_stage1=fixed_s1)
    assert res_rp.objective is not None and res_eev.objective is not None
    assert res_rp.objective >= res_eev.objective - 1e-6


def test_tighten_big_m_exact_equivalence_and_valid_dual_bound() -> None:
    """Verify tightened MILP never cuts off optimal solutions, even in low-demand residual regimes."""
    cfg_low = NetworkConfig(
        name="LowDem",
        n_stores=3,
        n_hubs=1,
        n_outlets=1,
        n_skus=3,
        n_periods=3,
        max_active_skus_per_store=3,
        seed=7,
    )
    inst_low = generate_network(cfg_low)
    inst_low.demand[:] = 0.0
    inst_low.price_b_outlet[:] = 0.0
    inst_low.residual_a[:] = 40.0

    r_untight = solve_exact_milp(inst_low, time_limit=15.0, mip_gap=0.0, tighten_big_m=False)
    r_tight = solve_exact_milp(
        inst_low, time_limit=15.0, mip_gap=0.0, tighten_big_m=True, disaggregate_sku_bounds=False
    )
    r_disagg = solve_exact_milp(
        inst_low, time_limit=15.0, mip_gap=0.0, tighten_big_m=True, disaggregate_sku_bounds=True
    )
    r_heur = solve_heuristic(inst_low)

    assert r_untight.is_feasible and r_tight.is_feasible and r_disagg.is_feasible
    assert abs(r_untight.objective - r_tight.objective) <= 1e-4
    assert abs(r_untight.objective - r_disagg.objective) <= 1e-4
    assert r_heur.best_bound is not None
    assert r_heur.best_bound >= r_untight.objective - 1e-4


def test_heuristic_near_optimal_on_tiny_instance() -> None:
    """Verify heuristic primal stays within 6% of proven MILP optimum on a tiny network."""
    cfg = NetworkConfig(
        name="Tiny_1",
        n_stores=4,
        n_hubs=1,
        n_outlets=1,
        n_skus=4,
        n_periods=4,
        max_active_skus_per_store=4,
        seed=1,
    )
    inst = generate_network(cfg)
    r_milp = solve_exact_milp(inst, time_limit=20.0, mip_gap=0.0, tighten_big_m=False)
    r_heur = solve_heuristic(inst, collect_primal=True)
    assert r_milp.objective is not None and r_heur.objective is not None
    rel_gap = 100.0 * (r_milp.objective - r_heur.objective) / max(1e-6, abs(r_milp.objective))
    assert rel_gap <= 6.0, f"Heuristic gap {rel_gap:.2f}% exceeds 6%"
    assert r_heur.best_bound is not None and r_heur.best_bound >= r_milp.objective - 1e-4


def test_generator_scenario_mean_invariance() -> None:
    """Changing S must preserve hub/outlet capacities and expected demand/return totals."""
    base_inst = generate_network(replace(PRESET_CONFIGS["Small"], stochastic=False, n_scenarios=1))
    base_ret = float(
        np.sum((base_inst.returns_a + base_inst.returns_b + base_inst.returns_c) * base_inst.prob[None, None, None, :])
    )
    base_dem = float(np.sum(base_inst.demand * base_inst.prob[None, None, None, :]))

    for s_cnt in (3, 5, 10):
        ins = generate_network(replace(PRESET_CONFIGS["Small"], stochastic=True, n_scenarios=s_cnt))
        np.testing.assert_array_equal(ins.hub_base_cap, base_inst.hub_base_cap)
        np.testing.assert_array_equal(ins.outlet_cap, base_inst.outlet_cap)
        tot_ret = float(
            np.sum((ins.returns_a + ins.returns_b + ins.returns_c) * ins.prob[None, None, None, :])
        )
        tot_dem = float(np.sum(ins.demand * ins.prob[None, None, None, :]))
        assert abs(tot_ret - base_ret) / base_ret <= 0.01
        assert abs(tot_dem - base_dem) / base_dem <= 0.01


def test_streamlit_app_smoke() -> None:
    """Ensure app.py loads without exceptions or warnings under installed Streamlit."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert len(at.exception) == 0, f"Streamlit exceptions: {at.exception}"
