"""Synthetic retail reverse logistics network generator.

Generates spatially embedded multi-echelon retail networks consisting of:
- Retail Stores (I) grouped into regional clusters
- Regional Refurbishment / Triage Hubs (H)
- Liquidation / Outlet Channels (L)
- Multi-SKU seasonal assortments (K), discrete planning periods (T),
  return condition grades (A: Mint, B: Minor Defect, C: Clearance),
  and stochastic return/demand scenarios (S) capturing normal weeks vs.
  post-promotion return spikes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class NetworkConfig:
    """Configuration parameters controlling synthetic instance generation."""

    name: str
    n_stores: int
    n_hubs: int
    n_outlets: int
    n_skus: int
    n_periods: int = 6
    n_scenarios: int = 1
    stochastic: bool = False
    max_active_skus_per_store: int = 28
    k_store_neighbors: int = 3
    k_store_hubs: int = 2
    k_store_outlets: int = 2
    k_hub_outlets: int = 2
    carbon_price: float = 0.08  # $ per kg CO2e
    return_volatility: float = 1.0  # Multiplier on return spike intensity
    seed: int = 42


PRESET_CONFIGS: Dict[str, NetworkConfig] = {
    "Micro": NetworkConfig(
        name="Micro",
        n_stores=7,
        n_hubs=2,
        n_outlets=1,
        n_skus=10,
        n_periods=6,
        max_active_skus_per_store=10,
    ),
    "Small": NetworkConfig(
        name="Small",
        n_stores=10,
        n_hubs=2,
        n_outlets=3,
        n_skus=20,
        n_periods=6,
        max_active_skus_per_store=20,
    ),
    "Medium": NetworkConfig(
        name="Medium",
        n_stores=50,
        n_hubs=5,
        n_outlets=5,
        n_skus=100,
        n_periods=6,
        max_active_skus_per_store=30,
    ),
    "Large": NetworkConfig(
        name="Large",
        n_stores=200,
        n_hubs=10,
        n_outlets=10,
        n_skus=500,
        n_periods=6,
        max_active_skus_per_store=25,
    ),
    "XL-250": NetworkConfig(
        name="XL-250",
        n_stores=228,
        n_hubs=12,
        n_outlets=10,
        n_skus=500,
        n_periods=6,
        max_active_skus_per_store=22,
    ),
}


@dataclass
class NetworkInstance:
    """Complete multi-echelon reverse logistics problem instance."""

    config: NetworkConfig
    stores: List[int]
    hubs: List[int]
    outlets: List[int]
    skus: List[int]
    periods: List[int]
    scenarios: List[int]
    scenario_labels: List[str]
    prob: np.ndarray  # (S,)

    # Coordinates (km in 200x200 region)
    store_coords: np.ndarray  # (I, 2)
    hub_coords: np.ndarray  # (H, 2)
    outlet_coords: np.ndarray  # (L, 2)
    store_cluster: np.ndarray  # (I,)

    # Sparse operational arcs
    edges_ss: List[Tuple[int, int]]
    edges_sh: List[Tuple[int, int]]
    edges_hs: List[Tuple[int, int]]
    edges_sl: List[Tuple[int, int]]
    edges_hl: List[Tuple[int, int]]

    # Edge distances (km)
    dist_ss: Dict[Tuple[int, int], float]
    dist_sh: Dict[Tuple[int, int], float]
    dist_hs: Dict[Tuple[int, int], float]
    dist_sl: Dict[Tuple[int, int], float]
    dist_hl: Dict[Tuple[int, int], float]

    # Store & hub active SKU assortments
    store_skus: Dict[int, Tuple[int, ...]]
    active_ss_skus: Dict[Tuple[int, int], Tuple[int, ...]]
    hub_skus: Dict[int, Tuple[int, ...]]

    # Demand and returns: shape (I, K, T, S)
    demand: np.ndarray
    returns_a: np.ndarray
    returns_b: np.ndarray
    returns_c: np.ndarray

    # Revenues and markdown salvage
    price_a: np.ndarray  # (K, T)
    price_b_store: np.ndarray  # (K, T)
    price_b_outlet: np.ndarray  # (K, L, T)
    salvage_c: np.ndarray  # (K, L, T)
    residual_a: np.ndarray  # (K,)

    # Unit operational, holding & penalty costs
    insp_cost: np.ndarray  # (I,)
    refurb_cost: np.ndarray  # (H, K)
    hold_store: np.ndarray  # (I,)
    hold_hub: np.ndarray  # (H,)
    disposal_cost: np.ndarray  # (K,)
    writeoff_b: np.ndarray  # (K,)

    # Variable arc transport + carbon penalty ($/unit)
    var_cost_ss: Dict[Tuple[int, int], float]
    var_cost_sh: Dict[Tuple[int, int], float]
    var_cost_hs: Dict[Tuple[int, int], float]
    var_cost_sl: Dict[Tuple[int, int], float]
    var_cost_hl: Dict[Tuple[int, int], float]

    carbon_kg_ss: Dict[Tuple[int, int], float]
    carbon_kg_sh: Dict[Tuple[int, int], float]
    carbon_kg_hs: Dict[Tuple[int, int], float]
    carbon_kg_sl: Dict[Tuple[int, int], float]
    carbon_kg_hl: Dict[Tuple[int, int], float]

    # Fixed costs, reservations, minimum batch sizes, & capacities
    hub_base_cap: np.ndarray  # (H,)
    hub_surge_cap: np.ndarray  # (H,)
    hub_fixed_base: np.ndarray  # (H,)
    hub_fixed_surge: np.ndarray  # (H,)
    outlet_cap: np.ndarray  # (L,)

    fixed_ss: Dict[Tuple[int, int], float]
    fixed_sh: Dict[Tuple[int, int], float]
    res_cost_sh: Dict[Tuple[int, int], float]
    spot_cost_sh: Dict[Tuple[int, int], float]
    fixed_hs: Dict[Tuple[int, int], float]
    fixed_sl: Dict[Tuple[int, int], float]
    fixed_hl: Dict[Tuple[int, int], float]

    cap_ss: Dict[Tuple[int, int], float]
    cap_sh: Dict[Tuple[int, int], float]
    cap_hs: Dict[Tuple[int, int], float]
    cap_sl: Dict[Tuple[int, int], float]
    cap_hl: Dict[Tuple[int, int], float]

    min_batch_ss: float = 3.0
    min_batch_sh: float = 4.0
    min_batch_hs: float = 3.0
    min_batch_sl: float = 4.0
    min_batch_hl: float = 4.0

    # Precomputed adjacency lookup lists for fast heuristic & model building
    out_ss: Dict[int, List[int]] = field(default_factory=dict)
    in_ss: Dict[int, List[int]] = field(default_factory=dict)
    out_sh: Dict[int, List[int]] = field(default_factory=dict)
    in_sh: Dict[int, List[int]] = field(default_factory=dict)
    out_hs: Dict[int, List[int]] = field(default_factory=dict)
    in_hs: Dict[int, List[int]] = field(default_factory=dict)
    out_sl: Dict[int, List[int]] = field(default_factory=dict)
    out_hl: Dict[int, List[int]] = field(default_factory=dict)

    @property
    def total_nodes(self) -> int:
        return len(self.stores) + len(self.hubs) + len(self.outlets)


def _pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _build_scenario_profiles(
    n_scenarios: int,
    n_periods: int,
    volatility: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Generate scenario probabilities, return multipliers, demand multipliers, and grade shifts.

    Always builds a realistic mixture of baseline weeks, post-promotion return
    spikes, and mild weeks. Multipliers are probability-mean normalized
    (E[ret_mult]=1, E[dem_mult]=1, E[grade_b_shift]=0) so Deterministic (S=1)
    and Stochastic (S in {3, 5, 10, ...}) instances share identical underlying
    expected return and demand levels.
    """
    latent_s = 5 if n_scenarios == 1 else n_scenarios

    if latent_s == 3:
        probs = np.array([0.25, 0.50, 0.25], dtype=float)
        labels = ["Low Return", "Baseline", "Post-Promo Spike"]
        ret_base = np.array([0.70, 1.00, 1.75])
        dem_base = np.array([1.12, 1.00, 0.88])
        grade_b_shift = np.array([-0.04, 0.00, 0.05])
    elif latent_s == 5:
        probs = np.array([0.15, 0.35, 0.22, 0.18, 0.10], dtype=float)
        labels = [
            "Mild Week",
            "Normal Baseline",
            "Seasonal Shift",
            "Promo Spike",
            "Severe Surge",
        ]
        ret_base = np.array([0.68, 0.96, 1.15, 1.65, 2.25])
        dem_base = np.array([1.12, 1.02, 0.96, 0.90, 0.82])
        grade_b_shift = np.array([-0.05, 0.00, 0.02, 0.05, 0.08])
    else:
        # General S scenarios (e.g. S=10): sample across regimes smoothly
        probs = np.ones(latent_s, dtype=float) / latent_s
        quantiles = np.linspace(0.05, 0.95, latent_s)
        ret_base = 0.65 + 1.65 * (quantiles ** 1.35)
        dem_base = 1.15 - 0.35 * quantiles
        grade_b_shift = -0.05 + 0.13 * quantiles
        labels = [
            "Promo Spike" if r > 1.45 else ("Mild" if r < 0.85 else "Normal")
            for r in ret_base
        ]
        labels = [f"S{s+1} ({lbl})" for s, lbl in enumerate(labels)]

    # Normalize raw regime profiles to exact unit mean (zero mean for grade shift)
    ret_norm = ret_base / float(np.dot(probs, ret_base))
    dem_norm = dem_base / float(np.dot(probs, dem_base))
    shift_norm = grade_b_shift - float(np.dot(probs, grade_b_shift))

    # Apply volatility scaling centered around 1.0, then re-normalize to preserve exact mean
    ret_mult_s = np.clip(1.0 + volatility * (ret_norm - 1.0), 0.35, 3.2)
    ret_mult_s = ret_mult_s / float(np.dot(probs, ret_mult_s))
    dem_mult_s = np.clip(1.0 + volatility * (dem_norm - 1.0), 0.55, 1.45)
    dem_mult_s = dem_mult_s / float(np.dot(probs, dem_mult_s))
    shift_s = np.clip(volatility * shift_norm, -0.10, 0.12)
    shift_s = shift_s - float(np.dot(probs, shift_s))

    # Time-varying post-promotion wave shape across periods (each scenario has unit time mean)
    time_wave = np.ones((latent_s, n_periods), dtype=float)
    for s in range(latent_s):
        if ret_mult_s[s] > 1.15:
            # Post-promo spike peaks sharply in t=1,2 (0-indexed) then eases
            wave = np.array(
                [0.75 + 0.85 * np.exp(-0.7 * abs(t - 1.4)) for t in range(n_periods)],
                dtype=float,
            )
            time_wave[s] = wave / float(np.mean(wave))
        else:
            wave = np.clip(1.0 + rng.normal(0.0, 0.04, size=n_periods), 0.8, 1.2)
            time_wave[s] = wave / float(np.mean(wave))

    ret_mult = ret_mult_s[:, None] * time_wave  # (latent_s, T)
    # Normalize per-period expected return multiplier so E_s[ret_mult[:, t]] == 1.0 across all S
    col_mean_ret = np.sum(probs[:, None] * ret_mult, axis=0, keepdims=True)
    ret_mult = ret_mult / np.maximum(1e-9, col_mean_ret)

    dem_mult = np.repeat(dem_mult_s[:, None], n_periods, axis=1)

    if n_scenarios == 1:
        # Exact expected-value deterministic scenario (ret_mult == 1.0, dem_mult == 1.0, shift == 0.0)
        exp_ret = np.sum(probs[:, None] * ret_mult, axis=0, keepdims=True)
        exp_dem = np.sum(probs[:, None] * dem_mult, axis=0, keepdims=True)
        exp_shift = np.array([float(np.sum(probs * shift_s))])
        return np.array([1.0]), ["Expected Mean"], exp_ret, exp_dem, exp_shift

    return probs, labels, ret_mult, dem_mult, shift_s


def generate_network(config: NetworkConfig) -> NetworkInstance:
    """Generate a reproducible synthetic multi-echelon reverse logistics instance."""
    rng = np.random.default_rng(config.seed)

    n_i = config.n_stores
    n_h = config.n_hubs
    n_l = config.n_outlets
    n_k = config.n_skus
    n_t = config.n_periods
    n_s = 1 if not config.stochastic else max(2, config.n_scenarios)

    stores = list(range(n_i))
    hubs = list(range(n_h))
    outlets = list(range(n_l))
    skus = list(range(n_k))
    periods = list(range(n_t))
    scenarios = list(range(n_s))

    # 1. Place hubs regionally and stores clustered around hubs (200x200 km region)
    hub_coords = rng.uniform(25.0, 175.0, size=(n_h, 2))
    if n_h >= 2:
        # Spread hubs mildly for cleaner geographic coverage
        angles = np.linspace(0, 2 * np.pi, n_h, endpoint=False) + rng.uniform(-0.2, 0.2, n_h)
        radii = rng.uniform(35.0, 75.0, size=n_h)
        hub_coords = np.column_stack(
            [100.0 + radii * np.cos(angles), 100.0 + radii * np.sin(angles)]
        )
        hub_coords = np.clip(hub_coords, 18.0, 182.0)

    store_cluster = np.array([i % n_h for i in range(n_i)], dtype=int)
    rng.shuffle(store_cluster)
    store_coords = np.zeros((n_i, 2), dtype=float)
    for i in range(n_i):
        c = store_cluster[i]
        # Regional cluster dispersion around hub c
        offset = rng.normal(0.0, 22.0, size=2)
        store_coords[i] = np.clip(hub_coords[c] + offset, 2.0, 198.0)

    # Outlets sit near regional fringes / outlet parks
    outlet_coords = np.zeros((n_l, 2), dtype=float)
    for l in range(n_l):
        angle = (2 * np.pi * l / max(1, n_l)) + 0.4
        rad = rng.uniform(68.0, 92.0)
        outlet_coords[l] = np.clip(
            [100.0 + rad * np.cos(angle), 100.0 + rad * np.sin(angle)], 5.0, 195.0
        )

    # 2. Sparse operational arcs
    dmat_ss = _pairwise_dist(store_coords, store_coords)
    dmat_sh = _pairwise_dist(store_coords, hub_coords)
    dmat_sl = _pairwise_dist(store_coords, outlet_coords)
    dmat_hl = _pairwise_dist(hub_coords, outlet_coords)

    k_ss = min(config.k_store_neighbors, max(0, n_i - 1))
    k_sh = min(config.k_store_hubs, n_h)
    k_sl = min(config.k_store_outlets, n_l)
    k_hl = min(config.k_hub_outlets, n_l)

    edges_ss_set = set()
    for i in stores:
        order = np.argsort(dmat_ss[i])
        nbrs = [int(j) for j in order if j != i][:k_ss]
        for j in nbrs:
            edges_ss_set.add((i, j))
            # Make lateral transshipment corridor symmetric so rebalancing works both ways
            edges_ss_set.add((j, i))
    edges_ss = sorted(edges_ss_set)

    edges_sh_set = set()
    edges_hs_set = set()
    for i in stores:
        order = np.argsort(dmat_sh[i])[:k_sh]
        for h in order:
            h_int = int(h)
            edges_sh_set.add((i, h_int))
            edges_hs_set.add((h_int, i))
    edges_sh = sorted(edges_sh_set)
    edges_hs = sorted(edges_hs_set)

    edges_sl = []
    for i in stores:
        order = np.argsort(dmat_sl[i])[:k_sl]
        for l in order:
            edges_sl.append((i, int(l)))

    edges_hl = []
    for h in hubs:
        order = np.argsort(dmat_hl[h])[:k_hl]
        for l in order:
            edges_hl.append((h, int(l)))

    dist_ss = {(i, j): float(dmat_ss[i, j]) for (i, j) in edges_ss}
    dist_sh = {(i, h): float(dmat_sh[i, h]) for (i, h) in edges_sh}
    dist_hs = {(h, i): float(dmat_sh[i, h]) for (h, i) in edges_hs}
    dist_sl = {(i, l): float(dmat_sl[i, l]) for (i, l) in edges_sl}
    dist_hl = {(h, l): float(dmat_hl[h, l]) for (h, l) in edges_hl}

    # Adjacency maps (sorted by ascending distance so index 0 is the closest node)
    out_ss: Dict[int, List[int]] = {i: [] for i in stores}
    in_ss: Dict[int, List[int]] = {i: [] for i in stores}
    for i, j in edges_ss:
        out_ss[i].append(j)
        in_ss[j].append(i)
    for i in stores:
        out_ss[i].sort(key=lambda j: dist_ss[(i, j)])
        in_ss[i].sort(key=lambda j: dist_ss[(j, i)])

    out_sh: Dict[int, List[int]] = {i: [] for i in stores}
    in_sh: Dict[int, List[int]] = {h: [] for h in hubs}
    for i, h in edges_sh:
        out_sh[i].append(h)
        in_sh[h].append(i)
    for i in stores:
        out_sh[i].sort(key=lambda h: dist_sh[(i, h)])
    for h in hubs:
        in_sh[h].sort(key=lambda i: dist_sh[(i, h)])

    out_hs: Dict[int, List[int]] = {h: [] for h in hubs}
    in_hs: Dict[int, List[int]] = {i: [] for i in stores}
    for h, i in edges_hs:
        out_hs[h].append(i)
        in_hs[i].append(h)
    for h in hubs:
        out_hs[h].sort(key=lambda i: dist_hs[(h, i)])
    for i in stores:
        in_hs[i].sort(key=lambda h: dist_hs[(h, i)])

    out_sl: Dict[int, List[int]] = {i: [] for i in stores}
    for i, l in edges_sl:
        out_sl[i].append(l)
    for i in stores:
        out_sl[i].sort(key=lambda l: dist_sl[(i, l)])

    out_hl: Dict[int, List[int]] = {h: [] for h in hubs}
    for h, l in edges_hl:
        out_hl[h].append(l)
    for h in hubs:
        out_hl[h].sort(key=lambda l: dist_hl[(h, l)])

    # 3. Regional SKU assortments (guarantees shared regional SKUs + full catalog coverage)
    n_active = min(n_k, config.max_active_skus_per_store)
    store_skus: Dict[int, Tuple[int, ...]] = {}
    if n_active >= n_k:
        all_skus = tuple(skus)
        for i in stores:
            store_skus[i] = all_skus
    else:
        # Partition catalog into regional blocks + core universal SKUs
        n_core = max(4, n_active // 4)
        core_skus = list(range(n_core))
        non_core = list(range(n_core, n_k))
        # Assign overlapping cluster slices so neighboring stores share ~65-75% SKUs
        cluster_blocks: Dict[int, List[int]] = {}
        block_size = max(n_active - n_core, len(non_core) // max(1, n_h))
        for c in range(n_h):
            start = (c * max(1, (len(non_core) - block_size) // max(1, n_h - 1))) if n_h > 1 else 0
            block = [non_core[(start + m) % len(non_core)] for m in range(min(len(non_core), block_size + 8))]
            cluster_blocks[c] = block

        covered = set(core_skus)
        for i in stores:
            c = int(store_cluster[i])
            pool = cluster_blocks[c]
            need = n_active - n_core
            if len(pool) <= need:
                chosen = list(pool)
            else:
                chosen = rng.choice(pool, size=need, replace=False).tolist()
            sk_list = sorted(set(core_skus + chosen))
            store_skus[i] = tuple(sk_list)
            covered.update(sk_list)

        # Ensure every single catalog SKU appears in at least 2 neighboring stores
        missing = [k for k in skus if k not in covered]
        for idx, k in enumerate(missing):
            i_primary = idx % n_i
            nbrs = [i_primary] + out_ss[i_primary][:1]
            for i_sel in nbrs:
                store_skus[i_sel] = tuple(sorted(set(store_skus[i_sel]) | {k}))

    active_ss_skus: Dict[Tuple[int, int], Tuple[int, ...]] = {}
    for i, j in edges_ss:
        common = tuple(sorted(set(store_skus[i]) & set(store_skus[j])))
        active_ss_skus[(i, j)] = common

    hub_skus: Dict[int, Tuple[int, ...]] = {}
    for h in hubs:
        union_set = set()
        for i in in_sh[h]:
            union_set.update(store_skus[i])
        hub_skus[h] = tuple(sorted(union_set))

    # 4. SKU Economics (Apparel / Fast-Fashion Price Tiers)
    base_price = rng.uniform(38.0, 96.0, size=n_k)
    # Mild seasonal markdown curve over periods even for primary/refurbished stock
    t_idx = np.arange(n_t, dtype=float)
    price_a = base_price[:, None] * np.exp(-0.03 * t_idx[None, :])
    price_b_store = price_a * rng.uniform(0.76, 0.84, size=(n_k, 1))

    outlet_mult = rng.uniform(0.90, 1.12, size=n_l)
    price_b_outlet = (
        base_price[:, None, None]
        * 0.54
        * outlet_mult[None, :, None]
        * np.exp(-0.07 * t_idx[None, None, :])
    )
    # Grade C dynamic markdown salvage decays steeply across periods (seasonal clearance)
    decay_rate = rng.uniform(0.14, 0.24, size=n_k)
    salvage_c = (
        base_price[:, None, None]
        * 0.31
        * outlet_mult[None, :, None]
        * np.exp(-decay_rate[:, None, None] * t_idx[None, None, :])
    )
    residual_a = base_price * 0.10  # Modest end-of-season residual (< any active sales channel)

    insp_cost = rng.uniform(0.9, 1.6, size=n_i)
    refurb_cost = rng.uniform(5.5, 11.5, size=(n_h, n_k))
    hold_store = rng.uniform(0.6, 1.2, size=n_i)
    hold_hub = rng.uniform(0.45, 0.9, size=n_h)
    disposal_cost = rng.uniform(1.2, 2.5, size=n_k)
    writeoff_b = base_price * 0.14  # Penalty for leaving Grade B unprocessed at horizon end

    # 5. Transport & Carbon Costs
    # ~0.016 kg CO2e per km per apparel unit; variable freight + carbon penalty
    def _arc_cost_carbon(dist: float, base_handling: float, rate_per_km: float) -> Tuple[float, float]:
        carbon_kg = 0.016 * dist
        var_c = base_handling + rate_per_km * dist + config.carbon_price * carbon_kg
        return float(var_c), float(carbon_kg)

    # Scale van/carton capacities proportionally to active store assortment so Big-M stays tight
    arc_scale = max(65.0, 3.2 * n_active)

    var_cost_ss, carbon_kg_ss = {}, {}
    fixed_ss, cap_ss = {}, {}
    for edge, d in dist_ss.items():
        vc, ck = _arc_cost_carbon(d, 0.85, 0.024)
        var_cost_ss[edge] = vc
        carbon_kg_ss[edge] = ck
        fixed_ss[edge] = float(11.0 + 0.14 * d)
        cap_ss[edge] = float(round(arc_scale, 0))

    var_cost_sh, carbon_kg_sh = {}, {}
    fixed_sh, res_cost_sh, spot_cost_sh, cap_sh = {}, {}, {}, {}
    for edge, d in dist_sh.items():
        vc, ck = _arc_cost_carbon(d, 0.95, 0.022)
        var_cost_sh[edge] = vc
        carbon_kg_sh[edge] = ck
        fixed_sh[edge] = float(12.0 + 0.14 * d)
        res_cost_sh[edge] = float(28.0 + 0.16 * d)
        spot_cost_sh[edge] = float(40.0 + 0.24 * d)
        cap_sh[edge] = float(round(2.1 * arc_scale, 0))

    var_cost_hs, carbon_kg_hs = {}, {}
    fixed_hs, cap_hs = {}, {}
    for edge, d in dist_hs.items():
        vc, ck = _arc_cost_carbon(d, 0.95, 0.022)
        var_cost_hs[edge] = vc
        carbon_kg_hs[edge] = ck
        fixed_hs[edge] = float(11.0 + 0.13 * d)
        cap_hs[edge] = float(round(1.25 * arc_scale, 0))

    var_cost_sl, carbon_kg_sl = {}, {}
    fixed_sl, cap_sl = {}, {}
    for edge, d in dist_sl.items():
        vc, ck = _arc_cost_carbon(d, 1.05, 0.026)
        var_cost_sl[edge] = vc
        carbon_kg_sl[edge] = ck
        fixed_sl[edge] = float(9.0 + 0.11 * d)
        cap_sl[edge] = float(round(1.2 * arc_scale, 0))

    var_cost_hl, carbon_kg_hl = {}, {}
    fixed_hl, cap_hl = {}, {}
    for edge, d in dist_hl.items():
        vc, ck = _arc_cost_carbon(d, 0.80, 0.020)
        var_cost_hl[edge] = vc
        carbon_kg_hl[edge] = ck
        fixed_hl[edge] = float(12.0 + 0.12 * d)
        cap_hl[edge] = float(round(2.5 * arc_scale, 0))

    # 6. Multi-period Stochastic Demand & Returns
    # Decouple base network/store draws (`rng`) from scenario draws (`rng_scen`)
    # so changing `stochastic` or `n_scenarios` preserves identical topology,
    # store profiles, capacities, and underlying expected demand/return means.
    rng_scen = np.random.default_rng(config.seed + 100_003)

    # Store tier (flagships vs standard stores create regional supply/demand imbalances!)
    store_tier = rng.choice([0.80, 1.0, 1.40], size=n_i, p=[0.30, 0.45, 0.25])
    # Clear omnichannel asymmetry: ~40% BORIS return-heavy, ~40% standard, ~20% low-volume boutique
    store_profile = np.array([i % 5 for i in range(n_i)], dtype=int)
    rng.shuffle(store_profile)
    is_return_heavy = np.isin(store_profile, [0, 2])
    is_low_vol = store_profile == 4
    return_propensity = np.where(
        is_return_heavy,
        rng.uniform(1.65, 2.35, size=n_i),
        np.where(is_low_vol, rng.uniform(0.14, 0.32, size=n_i), rng.uniform(0.50, 0.90, size=n_i)),
    )
    demand_propensity = np.where(
        is_return_heavy, rng.uniform(0.30, 0.65, size=n_i), rng.uniform(1.15, 1.95, size=n_i)
    )
    sku_pop = rng.uniform(0.65, 1.50, size=n_k)

    # Scenario profiles drawn from dedicated scenario RNG
    probs, scenario_labels, ret_mult, dem_mult, grade_b_shift = _build_scenario_profiles(
        n_s, n_t, config.return_volatility, rng_scen
    )

    demand = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
    returns_a = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
    returns_b = np.zeros((n_i, n_k, n_t, n_s), dtype=float)
    returns_c = np.zeros((n_i, n_k, n_t, n_s), dtype=float)

    # Track deterministic expected weekly return loads (invariant across S) for capacity calibration
    det_mean_b_per_store_t = np.zeros(n_i, dtype=float)
    det_exp_c_total = 0.0

    for i in stores:
        active_ks = np.array(store_skus[i], dtype=int)
        n_act = len(active_ks)
        # SKU-level demand & return mismatch within each store drives lateral transshipment
        dem_skew = rng.uniform(0.40, 1.60, size=n_act)
        ret_skew = rng.uniform(0.50, 1.65, size=n_act)
        base_dem_ik = (
            rng.uniform(2.2, 6.2, size=n_act)
            * store_tier[i]
            * demand_propensity[i]
            * sku_pop[active_ks]
            * dem_skew
        )
        base_ret_ik = (
            rng.uniform(3.8, 9.2, size=n_act)
            * store_tier[i]
            * return_propensity[i]
            * sku_pop[active_ks]
            * ret_skew
        )
        # Base weekly temporal variation drawn from main RNG (independent of S)
        base_noise_d = rng.uniform(0.84, 1.16, size=(n_t, n_act))
        base_noise_r = rng.uniform(0.82, 1.18, size=(n_t, n_act))

        det_r_it = base_ret_ik[None, :] * base_noise_r  # (T, n_act)
        det_mean_b_per_store_t[i] = float(np.sum(det_r_it) * 0.35) / max(1, n_t)
        det_exp_c_total += float(np.sum(det_r_it) * 0.20) / max(1, n_t)

        # Scenario-specific idiosyncratic noise centered to exact mean 1.0 under probs
        if n_s == 1:
            scen_noise_d = np.ones((1, n_t, n_act), dtype=float)
            scen_noise_r = np.ones((1, n_t, n_act), dtype=float)
        else:
            raw_sd = rng_scen.uniform(0.92, 1.08, size=(n_s, n_t, n_act))
            raw_sr = rng_scen.uniform(0.90, 1.10, size=(n_s, n_t, n_act))
            scen_noise_d = raw_sd / np.sum(probs[:, None, None] * raw_sd, axis=0, keepdims=True)
            scen_noise_r = raw_sr / np.sum(probs[:, None, None] * raw_sr, axis=0, keepdims=True)

        for s in scenarios:
            sh_b = float(np.clip(0.35 + grade_b_shift[s], 0.22, 0.50))
            sh_c = float(np.clip(0.20 + 0.5 * grade_b_shift[s], 0.12, 0.35))
            sh_a = 1.0 - sh_b - sh_c
            for t in periods:
                d_vals = np.round(base_dem_ik * base_noise_d[t] * dem_mult[s, t] * scen_noise_d[s, t], 1)
                r_tot = np.round(base_ret_ik * base_noise_r[t] * ret_mult[s, t] * scen_noise_r[s, t], 1)

                demand[i, active_ks, t, s] = d_vals
                returns_a[i, active_ks, t, s] = np.round(r_tot * sh_a, 1)
                returns_b[i, active_ks, t, s] = np.round(r_tot * sh_b, 1)
                returns_c[i, active_ks, t, s] = np.round(r_tot * sh_c, 1)

    # 7. Calibrate Hub & Outlet Capacities relative to deterministic base expected load
    # (guarantees identical hub/outlet capacities across S=1, 3, 5, 10 for same preset+seed)
    hub_base_cap = np.zeros(n_h, dtype=float)
    hub_surge_cap = np.zeros(n_h, dtype=float)
    hub_fixed_base = np.zeros(n_h, dtype=float)
    hub_fixed_surge = np.zeros(n_h, dtype=float)

    for h in hubs:
        # Primary catchment: stores whose nearest hub is h
        primary_stores = [i for i in stores if out_sh[i][0] == h]
        catchment_load = sum(det_mean_b_per_store_t[i] for i in primary_stores)
        if catchment_load < 1.0:
            catchment_load = float(np.sum(det_mean_b_per_store_t)) / max(1, n_h)
        # Base cap handles ~86% of average weekly load; surge adds +55% for return spikes
        hub_base_cap[h] = float(np.round(max(30.0, 0.86 * catchment_load), 0))
        hub_surge_cap[h] = float(np.round(max(18.0, 0.55 * catchment_load), 0))
        hub_fixed_base[h] = float(np.round(200.0 + 6.5 * hub_base_cap[h], 1))
        hub_fixed_surge[h] = float(np.round(150.0 + 8.0 * hub_surge_cap[h], 1))

    # Outlet weekly capacity relative to Grade C + spillover Grade B load
    outlet_cap = np.full(
        n_l,
        float(np.round(max(80.0, 2.35 * det_exp_c_total / max(1, n_l)), 0)),
        dtype=float,
    )

    return NetworkInstance(
        config=config,
        stores=stores,
        hubs=hubs,
        outlets=outlets,
        skus=skus,
        periods=periods,
        scenarios=scenarios,
        scenario_labels=scenario_labels,
        prob=probs,
        store_coords=store_coords,
        hub_coords=hub_coords,
        outlet_coords=outlet_coords,
        store_cluster=store_cluster,
        edges_ss=edges_ss,
        edges_sh=edges_sh,
        edges_hs=edges_hs,
        edges_sl=edges_sl,
        edges_hl=edges_hl,
        dist_ss=dist_ss,
        dist_sh=dist_sh,
        dist_hs=dist_hs,
        dist_sl=dist_sl,
        dist_hl=dist_hl,
        store_skus=store_skus,
        active_ss_skus=active_ss_skus,
        hub_skus=hub_skus,
        demand=demand,
        returns_a=returns_a,
        returns_b=returns_b,
        returns_c=returns_c,
        price_a=price_a,
        price_b_store=price_b_store,
        price_b_outlet=price_b_outlet,
        salvage_c=salvage_c,
        residual_a=residual_a,
        insp_cost=insp_cost,
        refurb_cost=refurb_cost,
        hold_store=hold_store,
        hold_hub=hold_hub,
        disposal_cost=disposal_cost,
        writeoff_b=writeoff_b,
        var_cost_ss=var_cost_ss,
        var_cost_sh=var_cost_sh,
        var_cost_hs=var_cost_hs,
        var_cost_sl=var_cost_sl,
        var_cost_hl=var_cost_hl,
        carbon_kg_ss=carbon_kg_ss,
        carbon_kg_sh=carbon_kg_sh,
        carbon_kg_hs=carbon_kg_hs,
        carbon_kg_sl=carbon_kg_sl,
        carbon_kg_hl=carbon_kg_hl,
        hub_base_cap=hub_base_cap,
        hub_surge_cap=hub_surge_cap,
        hub_fixed_base=hub_fixed_base,
        hub_fixed_surge=hub_fixed_surge,
        outlet_cap=outlet_cap,
        fixed_ss=fixed_ss,
        fixed_sh=fixed_sh,
        res_cost_sh=res_cost_sh,
        spot_cost_sh=spot_cost_sh,
        fixed_hs=fixed_hs,
        fixed_sl=fixed_sl,
        fixed_hl=fixed_hl,
        cap_ss=cap_ss,
        cap_sh=cap_sh,
        cap_hs=cap_hs,
        cap_sl=cap_sl,
        cap_hl=cap_hl,
        out_ss=out_ss,
        in_ss=in_ss,
        out_sh=out_sh,
        in_sh=in_sh,
        out_hs=out_hs,
        in_hs=in_hs,
        out_sl=out_sl,
        out_hl=out_hl,
    )
