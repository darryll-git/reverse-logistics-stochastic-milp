# Mathematical Formulation: Multi-Echelon Reverse Logistics & Returns Re-Routing

This document presents the exact **Two-Stage Stochastic Mixed-Integer Linear Programming (MILP)** formulation implemented in [`src/exact_milp.py`](../src/exact_milp.py). Setting $|S| = 1$ with probability $p_1 = 1$ and expected return/demand profiles reduces the formulation identically to **Deterministic Mode**.

---

## 1. Sets and Indices

| Symbol | Description |
| :--- | :--- |
| $I$ | Set of retail stores, indexed by $i, j \in I$ |
| $H$ | Set of regional refurbishment / triage hubs, indexed by $h \in H$ |
| $L$ | Set of liquidation / outlet channels, indexed by $l \in L$ |
| $K$ | Set of catalog SKUs, indexed by $k \in K$ |
| $K_i \subseteq K$ | Active SKU assortment carried/returned at store $i \in I$ |
| $K_{ij} = K_i \cap K_j$ | Shared SKUs eligible for lateral transshipment on arc $(i, j)$ |
| $K^{\text{hub}}_h = \bigcup_{i:(i,h)\in\mathcal{E}^{SH}} K_i$ | Active SKUs processed within hub $h$'s regional catchment |
| $G = \{A, B, C\}$ | Return condition grades ($A$: Mint, $B$: Minor Defect, $C$: End-of-Life/Clearance) |
| $T = \{0, \dots, |T|-1\}$ | Discrete weekly planning periods, indexed by $t \in T$ (final period $t_{\max} = |T|-1$) |
| $S$ | Set of stochastic return and demand scenarios, indexed by $s \in S$ |
| $\mathcal{E}^{SS} \subset I \times I$ | Sparse regional store-to-store lateral transshipment arcs ($i \neq j$) |
| $\mathcal{E}^{SH} \subset I \times H$ | Store-to-hub collection arcs (nearest $k_{SH}$ regional hubs per store) |
| $\mathcal{E}^{HS} \subset H \times I$ | Hub-to-store post-refurbishment re-dispatch arcs |
| $\mathcal{E}^{SL} \subset I \times L$ | Direct store-to-outlet clearance arcs |
| $\mathcal{E}^{HL} \subset H \times L$ | Hub-to-outlet discounted refurbishment overflow arcs |

---

## 2. Model Parameters

### Stochastic Supply, Demand, and Probabilities
- $p_s \in (0, 1]$: Probability of scenario $s \in S$, satisfying $\sum_{s \in S} p_s = 1$.
- $r^A_{i,k,t,s}, r^B_{i,k,t,s}, r^C_{i,k,t,s} \ge 0$: Returned units of SKU $k \in K_i$ arriving at store $i$ in period $t$ under scenario $s$, partitioned by condition grades $A$, $B$, and $C$.
- $d_{i,k,t,s} \ge 0$: Addressable retail store demand for SKU $k \in K_i$ at store $i$ in period $t$ under scenario $s$.

### Economic & Sustainability Parameters
- $v^A_{k,t}$: Unit full-price recovery revenue of Grade $A$ SKU $k$ sold at a store in period $t$.
- $v^B_{k,t}$: Unit reconditioned retail price of refurbished Grade $B$ SKU $k$ sold at a store in period $t$.
- $v^{B,\text{out}}_{k,l,t}$: Unit discounted revenue of refurbished Grade $B$ SKU $k$ routed from a hub to outlet $l$ in period $t$.
- $v^C_{k,l,t}$: Dynamic markdown salvage value of Grade $C$ SKU $k$ cleared via outlet $l$ in period $t$, decaying exponentially across periods ($v^C_{k,l,t} = v^C_{k,l,0} e^{-\delta_k t}$).
- $\rho^A_k, \rho^B_k$: End-of-horizon residual inventory value for unsold Grade $A$ ($\rho^A_k$) and store-positioned Grade $B$ ($\rho^B_k = 0.50 \rho^A_k$). Finished hub buffer ($I^{B,\text{fin}}_{h,k,t_{\max},s}$) receives zero residual credit, while unprocessed hub buffer ($I^{B,\text{hub}}_{h,k,t_{\max},s}$) and uncollected store Grade $B$ ($I^{B,\text{store}}_{i,k,t_{\max},s}$) incur write-off penalty $c^{\text{wo}}_k$.
- $c^{\text{insp}}_i$: Unit in-store inspection and re-tagging cost for Grade $A$ re-injection.
- $c^{\text{ref}}_{h,k}$: Unit repair and refurbishment cost for Grade $B$ SKU $k$ at hub $h$.
- $h^{\text{store}}_i, h^{\text{hub}}_h$: Per-unit, per-period inventory holding cost at store $i$ and hub $h$.
- $c^{\text{disp}}_k$: Unit responsible recycling/disposal cost for unliquidated Grade $C$.
- $c^{\text{wo}}_k$: End-of-horizon write-off penalty per unit of unprocessed Grade $B$ remaining at stores or hubs at $t_{\max}$.
- $c^{\text{tr}}_{uv}, e_{uv}$: Variable per-unit reverse transport cost and carbon footprint ($\text{kg CO}_2\text{e}/\text{unit}$) on arc $(u,v)$. Combined unit transit-carbon cost is $\hat{c}_{uv} = c^{\text{tr}}_{uv} + \gamma^{\text{carb}} e_{uv}$, where $\gamma^{\text{carb}}$ is the carbon price (\$/$\text{kg CO}_2\text{e}$).

### Fixed Setup Costs, Batch Minimums & Capacities
- $C^{\text{base}}_h, C^{\text{surge}}_h$: Weekly baseline and overtime/surge refurbishment capacities at hub $h$, with fixed weekly activation costs $F^{\text{base}}_h$ and $F^{\text{surge}}_h$.
- $C^{\text{out}}_l$: Weekly intake capacity at liquidation/outlet channel $l$.
- $F^{SS}_{ij}, F^{SH}_{ih}, F^{HS}_{hi}, F^{SL}_{il}, F^{HL}_{hl}$: Fixed carton/truck dispatch cost per active period on each arc tier.
- $F^{\text{res}}_{ih}, F^{\text{spot}}_{ih}$: First-stage trunk lane reservation fee and second-stage spot carrier surcharge for unreserved store-to-hub dispatches.
- $m^{\min}_{SS}, m^{\min}_{SH}, m^{\min}_{HS}, m^{\min}_{SL}, m^{\min}_{HL}$: Minimum economic batch size required to trigger a dispatch on each arc tier.
- $U_{uv}, U^{\text{sku}}_{uvkts}, M_{uvts}$: Physical arc capacity $U_{uv}$, disaggregated per-SKU valid upper bound $U^{\text{sku}}_{uvkts}$, and tightened aggregate Big-M upper bound $M_{uvts} \le U_{uv}$ on arc $(u,v)$ in $(t,s)$.

---

## 3. Decision Variables

### First-Stage ("Here-and-Now") Variables
Committed before the stochastic return spike / scenario $s \in S$ is realized:
- $z^{\text{base}}_{h,t} \in \{0, 1\}$: $1$ if hub $h$'s baseline refurbishment shift is active in period $t$; $0$ otherwise.
- $z^{\text{surge}}_{h,t} \in \{0, 1\}$: $1$ if hub $h$'s overtime/surge refurbishment shift is activated in period $t$; $0$ otherwise.
- $v^{SH}_{i,h,t} \in \{0, 1\}$: $1$ if store $i$ reserves a contracted reverse trunk lane to hub $h$ in period $t$; $0$ otherwise.

### Second-Stage ("Wait-and-See" Recourse) Variables
Determined per scenario $s \in S$ and period $t \in T$:
- **Arc Dispatch Triggers**: $y^{SS}_{i,j,t,s}, y^{SH}_{i,h,t,s}, y^{HS}_{h,i,t,s}, y^{SL}_{i,l,t,s}, y^{HL}_{h,l,t,s} \in \{0, 1\}$.
- **Spot Carrier Activation**: $s^{SH}_{i,h,t,s} \in [0, 1]$ indicating an uncontracted store-to-hub spot dispatch.
- **Multi-Commodity Arc Flows ($\ge 0$)**:
  - $x^{SS}_{i,j,k,t,s}$: Grade $A$ lateral store-to-store transshipment flow ($k \in K_{ij}$).
  - $x^{SH}_{i,h,k,t,s}$: Grade $B$ store-to-hub collection flow ($k \in K_i$).
  - $x^{HS}_{h,i,k,t,s}$: Refurbished Grade $B$ hub-to-store re-dispatch flow ($k \in K_i$).
  - $x^{SL}_{i,l,k,t,s}$: Grade $C$ store-to-outlet clearance flow ($k \in K_i$).
  - $x^{HL}_{h,l,k,t,s}$: Refurbished Grade $B$ hub-to-outlet discounted flow ($k \in K^{\text{hub}}_h$).
- **Processing, Sales & Disposal ($\ge 0$)**:
  - $q^A_{i,k,t,s}, q^B_{i,k,t,s}$: Store retail sales fulfilled by Grade $A$ and refurbished Grade $B$.
  - $w^{\text{ref}}_{h,k,t,s}$: Grade $B$ units refurbished at hub $h$ in period $t$ (requiring a 1-week turnaround; hence $w^{\text{ref}}_{h,k,-1,s} = 0$ and $w^{\text{ref}}_{h,k,t_{\max},s} = 0$).
  - $u^{\text{disp}}_{i,k,t,s}$: Grade $C$ units routed to local recycling/disposal at store $i$.
- **Multi-Period Inventory States ($\ge 0$)**:
  - $I^A_{i,k,t,s}, I^{B,\text{store}}_{i,k,t,s}, I^{B,\text{ret}}_{i,k,t,s}, I^C_{i,k,t,s}$: End-of-period store buffers for Grade $A$, uncollected Grade $B$, returned refurbished Grade $B$, and uncleared Grade $C$ (with initial $I_{\cdot, -1, s} = 0$).
  - $I^{B,\text{hub}}_{h,k,t,s}, I^{B,\text{fin}}_{h,k,t,s}$: End-of-period hub unprocessed backlog and finished refurbished buffer.

---

## 4. Objective Function

Maximize expected net circular recovery profit across all stages and scenarios:

$$
\max \; \Pi = -\sum_{t \in T} \left[ \sum_{h \in H} \left( F^{\text{base}}_h z^{\text{base}}_{h,t} + F^{\text{surge}}_h z^{\text{surge}}_{h,t} \right) + \sum_{(i,h) \in \mathcal{E}^{SH}} F^{\text{res}}_{ih} v^{SH}_{i,h,t} \right] + \sum_{s \in S} p_s \Big( \mathcal{R}_s - \mathcal{C}^{\text{op}}_s - \mathcal{C}^{\text{tr}}_s - \mathcal{C}^{\text{fix}}_s - \mathcal{C}^{\text{inv}}_s \Big)
$$

where the scenario-$s$ revenue and cost components are:

$$
\begin{aligned}
\mathcal{R}_s &= \sum_{t \in T} \left[ \sum_{i \in I}\sum_{k \in K_i} \left( v^A_{k,t} q^A_{i,k,t,s} + v^B_{k,t} q^B_{i,k,t,s} \right) + \sum_{(i,l)\in\mathcal{E}^{SL}}\sum_{k \in K_i} v^C_{k,l,t} x^{SL}_{i,l,k,t,s} + \sum_{(h,l)\in\mathcal{E}^{HL}}\sum_{k \in K^{\text{hub}}_h} v^{B,\text{out}}_{k,l,t} x^{HL}_{h,l,k,t,s} \right] \\
&\quad + \sum_{i \in I}\sum_{k \in K_i} \left( \rho^A_k I^A_{i,k,t_{\max},s} + \rho^B_k I^{B,\text{ret}}_{i,k,t_{\max},s} \right) \\
\mathcal{C}^{\text{op}}_s &= \sum_{t \in T} \left[ \sum_{i \in I}\sum_{k \in K_i} c^{\text{insp}}_i q^A_{i,k,t,s} + \sum_{h \in H}\sum_{k \in K^{\text{hub}}_h} c^{\text{ref}}_{h,k} w^{\text{ref}}_{h,k,t,s} \right] \\
\mathcal{C}^{\text{tr}}_s &= \sum_{t \in T} \left[ \sum_{(i,j)\in\mathcal{E}^{SS}}\sum_{k \in K_{ij}} \hat{c}^{SS}_{ij} x^{SS}_{i,j,k,t,s} + \sum_{(i,h)\in\mathcal{E}^{SH}}\sum_{k \in K_i} \hat{c}^{SH}_{ih} x^{SH}_{i,h,k,t,s} + \sum_{(h,i)\in\mathcal{E}^{HS}}\sum_{k \in K_i} \hat{c}^{HS}_{hi} x^{HS}_{h,i,k,t,s} \right. \\
&\qquad\quad \left. + \sum_{(i,l)\in\mathcal{E}^{SL}}\sum_{k \in K_i} \hat{c}^{SL}_{il} x^{SL}_{i,l,k,t,s} + \sum_{(h,l)\in\mathcal{E}^{HL}}\sum_{k \in K^{\text{hub}}_h} \hat{c}^{HL}_{hl} x^{HL}_{h,l,k,t,s} \right] \\
\mathcal{C}^{\text{fix}}_s &= \sum_{t \in T} \left[ \sum_{(i,j)\in\mathcal{E}^{SS}} F^{SS}_{ij} y^{SS}_{i,j,t,s} + \sum_{(i,h)\in\mathcal{E}^{SH}} \left( F^{SH}_{ih} y^{SH}_{i,h,t,s} + F^{\text{spot}}_{ih} s^{SH}_{i,h,t,s} \right) + \sum_{(h,i)\in\mathcal{E}^{HS}} F^{HS}_{hi} y^{HS}_{h,i,t,s} \right. \\
&\qquad\quad \left. + \sum_{(i,l)\in\mathcal{E}^{SL}} F^{SL}_{il} y^{SL}_{i,l,t,s} + \sum_{(h,l)\in\mathcal{E}^{HL}} F^{HL}_{hl} y^{HL}_{h,l,t,s} \right] \\
\mathcal{C}^{\text{inv}}_s &= \sum_{t \in T} \left[ \sum_{i \in I}\sum_{k \in K_i} \left( c^{\text{disp}}_k u^{\text{disp}}_{i,k,t,s} + h^{\text{store}}_i \big( I^A_{i,k,t,s} + I^{B,\text{store}}_{i,k,t,s} + I^{B,\text{ret}}_{i,k,t,s} + I^C_{i,k,t,s} \big) \right) \right. \\
&\qquad\quad \left. + \sum_{h \in H}\sum_{k \in K^{\text{hub}}_h} h^{\text{hub}}_h \big( I^{B,\text{hub}}_{h,k,t,s} + I^{B,\text{fin}}_{h,k,t,s} \big) \right] \\
&\quad + \sum_{i \in I}\sum_{k \in K_i} \left( c^{\text{wo}}_k I^{B,\text{store}}_{i,k,t_{\max},s} + c^{\text{disp}}_k I^C_{i,k,t_{\max},s} \right) + \sum_{h \in H}\sum_{k \in K^{\text{hub}}_h} c^{\text{wo}}_k I^{B,\text{hub}}_{h,k,t_{\max},s}
\end{aligned}
$$

---

## 5. Constraints

### First-Stage Hub Shift Precedence
$$
z^{\text{surge}}_{h,t} \le z^{\text{base}}_{h,t} \qquad \forall h \in H,\; t \in T
$$

### Multi-Period Flow Conservation (per Scenario $s \in S, t \in T$)

1. **Grade $A$ Store Flow Balance** ($\forall i \in I, k \in K_i$):
$$
I^A_{i,k,t-1,s} + r^A_{i,k,t,s} + \sum_{j:(j,i)\in\mathcal{E}^{SS}, k\in K_j} x^{SS}_{j,i,k,t,s} = q^A_{i,k,t,s} + \sum_{j:(i,j)\in\mathcal{E}^{SS}, k\in K_j} x^{SS}_{i,j,k,t,s} + I^A_{i,k,t,s}
$$

2. **Grade $B$ Store Uncollected Balance** ($\forall i \in I, k \in K_i$):
$$
I^{B,\text{store}}_{i,k,t-1,s} + r^B_{i,k,t,s} = \sum_{h:(i,h)\in\mathcal{E}^{SH}} x^{SH}_{i,h,k,t,s} + I^{B,\text{store}}_{i,k,t,s}
$$

3. **Grade $B$ Hub Unprocessed Backlog Balance** ($\forall h \in H, k \in K^{\text{hub}}_h$):
$$
I^{B,\text{hub}}_{h,k,t-1,s} + \sum_{i:(i,h)\in\mathcal{E}^{SH}, k\in K_i} x^{SH}_{i,h,k,t,s} = w^{\text{ref}}_{h,k,t,s} + I^{B,\text{hub}}_{h,k,t,s}
$$

4. **Grade $B$ Hub Finished Refurbished Balance (1-Week Turnaround Lag)** ($\forall h \in H, k \in K^{\text{hub}}_h$):
$$
I^{B,\text{fin}}_{h,k,t-1,s} + w^{\text{ref}}_{h,k,t-1,s} = \sum_{i:(h,i)\in\mathcal{E}^{HS}, k\in K_i} x^{HS}_{h,i,k,t,s} + \sum_{l:(h,l)\in\mathcal{E}^{HL}} x^{HL}_{h,l,k,t,s} + I^{B,\text{fin}}_{h,k,t,s}
$$
with $w^{\text{ref}}_{h,k,-1,s} = w^{\text{ref}}_{h,k,t_{\max},s} = 0$ so items collected and refurbished in week $t$ cannot be re-dispatched and sold until week $t+1$.

5. **Grade $B$ Store Refurbished Inventory Balance** ($\forall i \in I, k \in K_i$):
$$
I^{B,\text{ret}}_{i,k,t-1,s} + \sum_{h:(h,i)\in\mathcal{E}^{HS}} x^{HS}_{h,i,k,t,s} = q^B_{i,k,t,s} + I^{B,\text{ret}}_{i,k,t,s}
$$

6. **Grade $C$ Store Clearance & Disposal Balance** ($\forall i \in I, k \in K_i$):
$$
I^C_{i,k,t-1,s} + r^C_{i,k,t,s} = \sum_{l:(i,l)\in\mathcal{E}^{SL}} x^{SL}_{i,l,k,t,s} + u^{\text{disp}}_{i,k,t,s} + I^C_{i,k,t,s}
$$

### Demand, Hub Refurbishment & Outlet Capacity Constraints ($\forall t \in T, s \in S$)

7. **Store Addressable Demand Cap** ($\forall i \in I, k \in K_i$):
$$
q^A_{i,k,t,s} + q^B_{i,k,t,s} \le d_{i,k,t,s}
$$

8. **Hub Weekly Refurbishment Capacity** ($\forall h \in H$):
$$
\sum_{k \in K^{\text{hub}}_h} w^{\text{ref}}_{h,k,t,s} \le C^{\text{base}}_h z^{\text{base}}_{h,t} + C^{\text{surge}}_h z^{\text{surge}}_{h,t}
$$

9. **Liquidation Outlet Weekly Intake Capacity** ($\forall l \in L$):
$$
\sum_{i:(i,l)\in\mathcal{E}^{SL}} \sum_{k \in K_i} x^{SL}_{i,l,k,t,s} + \sum_{h:(h,l)\in\mathcal{E}^{HL}} \sum_{k \in K^{\text{hub}}_h} x^{HL}_{h,l,k,t,s} \le C^{\text{out}}_l
$$

### Fixed-Charge Arc Dispatch, Minimum Batch & Disaggregated Linking Constraints ($\forall t \in T, s \in S$)

10. **Store-to-Store Transshipment** ($\forall (i,j) \in \mathcal{E}^{SS}$):
$$
m^{\min}_{SS} \, y^{SS}_{i,j,t,s} \le \sum_{k \in K_{ij}} x^{SS}_{i,j,k,t,s} \le M^{SS}_{i,j,t,s} \, y^{SS}_{i,j,t,s}, \qquad x^{SS}_{i,j,k,t,s} \le U^{\text{sku},SS}_{i,j,k,t,s} \, y^{SS}_{i,j,t,s} \; \forall k \in K_{ij}
$$

11. **Store-to-Hub Collection & Spot Carrier Trigger** ($\forall (i,h) \in \mathcal{E}^{SH}$):
$$
m^{\min}_{SH} \, y^{SH}_{i,h,t,s} \le \sum_{k \in K_i} x^{SH}_{i,h,k,t,s} \le M^{SH}_{i,h,t,s} \, y^{SH}_{i,h,t,s}, \qquad x^{SH}_{i,h,k,t,s} \le U^{\text{sku},SH}_{i,h,k,t,s} \, y^{SH}_{i,h,t,s} \; \forall k \in K_i, \qquad s^{SH}_{i,h,t,s} \ge y^{SH}_{i,h,t,s} - v^{SH}_{i,h,t}
$$

12. **Hub-to-Store, Store-to-Outlet, and Hub-to-Outlet Batch & Disaggregated Bounds**:
$$
\begin{aligned}
m^{\min}_{HS} \, y^{HS}_{h,i,t,s} &\le \sum_{k \in K_i} x^{HS}_{h,i,k,t,s} \le M^{HS}_{h,i,t,s} \, y^{HS}_{h,i,t,s}, & x^{HS}_{h,i,k,t,s} &\le U^{\text{sku},HS}_{h,i,k,t,s} \, y^{HS}_{h,i,t,s} & \forall (h,i) \in \mathcal{E}^{HS} \\
m^{\min}_{SL} \, y^{SL}_{i,l,t,s} &\le \sum_{k \in K_i} x^{SL}_{i,l,k,t,s} \le M^{SL}_{i,l,t,s} \, y^{SL}_{i,l,t,s}, & x^{SL}_{i,l,k,t,s} &\le U^{\text{sku},SL}_{i,l,k,t,s} \, y^{SL}_{i,l,t,s} & \forall (i,l) \in \mathcal{E}^{SL} \\
m^{\min}_{HL} \, y^{HL}_{h,l,t,s} &\le \sum_{k \in K^{\text{hub}}_h} x^{HL}_{h,l,k,t,s} \le M^{HL}_{h,l,t,s} \, y^{HL}_{h,l,t,s}, & x^{HL}_{h,l,k,t,s} &\le U^{\text{sku},HL}_{h,l,k,t,s} \, y^{HL}_{h,l,t,s} & \forall (h,l) \in \mathcal{E}^{HL}
\end{aligned}
$$
where $U^{\text{sku}}_{uvkts}$ tightens each SKU flow using **strictly valid supply- and capacity-based bounds** (source cumulative arrivals / connected-component Grade $A$ supply, 1-week hub lag with $t \ge 1$ for $\mathcal{E}^{HS}, \mathcal{E}^{HL}$, and outlet intake caps $C^{\text{out}}_l$)—never demand-side cutoffs that could exclude residual-value or minimum-batch padding optima—and $M_{uvts} = \min(U_{uv}, \sum_k U^{\text{sku}}_{uvkts})$. By default, `build_pyomo_model` applies $x_{uvkts} \le U^{\text{sku}}_{uvkts}$ as **variable upper bounds** rather than extra disaggregated linking rows (`disaggregate_sku_bounds=False`) so HiGHS preserves compact LP scaling; enabling `disaggregate_sku_bounds=True` adds the explicit rows above.

> **Unified Optimality Gap Convention**: Across `exact_milp.py`, `heuristic_solver.py`, `benchmark.py`, and `app.py`, all maximization optimality gaps vs. dual upper bounds use $\text{Gap}(\%) = 100 \cdot \max(0, \text{UB} - \text{Obj}) / \max(10^{-6}, |\text{UB}|)$. Note that `FlowBreakdown.grade_a_local_units` reports **total** Grade $A$ store sales (local plus incoming lateral transshipments), and `grade_b_sold_units` reports total refurbished Grade $B$ store sales.

---

## 6. Relationship to Forward Transshipment & Markdown Models

This formulation builds directly on the structural mechanics of forward fast-fashion network optimization—specifically **Naderi, Kılıç, and Daşcı (IJPE 2020)** on capacitated lateral transshipment and **Naderi, Daşcı, and Kılıç (IJPR 2025)** on joint transshipment, markdown pricing, and clearance decisions—while introducing four structural shifts inherent to circular reverse logistics:

| Modeling Dimension | Forward Transshipment & Markdown (IJPE 2020 / IJPR 2025) | Reverse Logistics & Returns Re-Routing (This Prototype) |
| :--- | :--- | :--- |
| **Supply Origin & Predictability** | Known post-launch store inventory surpluses after early-season demand observations. | Exogenous, stochastic multi-grade return inflows ($r^A, r^B, r^C$) prone to post-promotion volume spikes. |
| **Condition Heterogeneity** | Homogeneous first-quality retail stock across stores. | Three-tier grade partitioning ($G=\{A, B, C\}$): only Grade $A$ may move laterally between stores; Grade $B$ requires multi-echelon hub processing. |
| **Bottleneck Coupling** | Store shelf/handling capacities and minimum transfer batch sizes on $(i,j)$ links. | Shared weekly **hub refurbishment shift capacities** ($C^{\text{base}}_h, C^{\text{surge}}_h$) coupling all SKUs, stores, and scenarios, alongside minimum arc batch thresholds. |
| **Clearance & Sustainability** | Store-level endogenous markdown pricing tiers and clearance tagging to free forward shelf space. | Time-decaying outlet salvage curves ($v^C_{k,l,t}$), outlet absorption caps ($C^{\text{out}}_l$), explicit distance-based $\text{CO}_2$ penalties ($\gamma^{\text{carb}} e_{uv}$), and endogenous disposal vs. recovery cutoffs. |
| **Stochastic Structure** | Deterministic mid-season re-optimization or Benders/Lagrangian decomposition over store subproblems. | Two-stage recourse: hub shifts and trunk lane contracts committed before spike realization, followed by scenario-dependent routing and batch consolidation. |

---

## 7. Quick Start & Run Commands

```bash
pip install -r requirements.txt          # Install Pyomo, HiGHS (highspy), NumPy/Pandas, Matplotlib, Streamlit
python -m pytest                         # Run feasibility, objective parity, and Stage-1 tests
python -m src.benchmark                  # Run MILP tightening, Lagrangian, and VSS benchmark -> results/
streamlit run app.py                     # Launch interactive network & cost dashboard
```
