# Una 理论笔记：零启发式统一场–阻尼–制动控制框架（Stage 4c → 5b；前代号 HolyGrail2027）

> 注：本文件主体记录 Python 阶段（Stage 4c–8）的演化与数值锚点；纯 C++20 **`N_sqrtConc_sat`** 与最新零回退 **`exact_stop_curve.hpp`** 及外部基线对照见第 11 节、[cpp/README.md](../cpp/README.md) 与 [outputs/cpp_baselines/summary.json](../outputs/cpp_baselines/summary.json)。

> 状态：研究草稿（独立实验项目）。仅记录**已实现且可复核**的公式、数值结果与失败边界，不把未证明的猜想写成定理。  
> 参考实现：[hg/socp_qoco.py](../hg/socp_qoco.py)、[stage4_zero_heuristic.py](../legacy/stage4_zero_heuristic.py)、[stage4b_viability.py](../legacy/stage4b_viability.py)、[stage4c_clean_physics.py](../legacy/stage4c_clean_physics.py)、[stage5_unified_socp.py](../legacy/stage5_unified_socp.py)、[stage5b_stop_curve_swap.py](../legacy/stage5b_stop_curve_swap.py)、[stage5c_all_coupled_stopcurve.py](../legacy/stage5c_all_coupled_stopcurve.py)、[stage6_distributed_admm.py](../legacy/stage6_distributed_admm.py)、[stage7_full_distributed.py](../legacy/stage7_full_distributed.py)、[stage7b_narrow_diag.py](../legacy/stage7b_narrow_diag.py)、[stage8_qoco_warm_exact.py](../legacy/stage8_qoco_warm_exact.py)。  
> 严谨证明草稿：[proofs.md](proofs.md)。  
> 原始证据：[stage4_summary.json](../outputs/stage4/stage4_summary.json)、[stage4b_viability_summary.json](../outputs/stage4/stage4b_viability_summary.json)、[stage4c_clean_physics_summary.json](../outputs/stage4/stage4c_clean_physics_summary.json)、[stage5_core.json](../outputs/stage5/stage5_core.json)、[stage5_swap.json](../outputs/stage5/stage5_swap.json)、[stage5_ext.json](../outputs/stage5/stage5_ext.json)、[stage5b_stop_curve.json](../outputs/stage5/stage5b_stop_curve.json)、[stage5c_rest.json](../outputs/stage5/stage5c_rest.json)、[stage5c_ext.json](../outputs/stage5/stage5c_ext.json)、[stage6_admm_summary.json](../outputs/stage6/stage6_admm_summary.json)、[stage7_full_distributed.json](../outputs/stage7/stage7_full_distributed.json)、[stage7b_narrow_diag.json](../outputs/stage7/stage7b_narrow_diag.json)、[stage7_post_fix_verify.json](../outputs/stage7/stage7_post_fix_verify.json)、[stage8_summary.json](../outputs/stage8/stage8_summary.json)。

---

## 1. 一句话定位

将多无人机任务（编队、遍历搜索、持续巡逻、狭窄穿越、迷宫寻路、牧羊、异构协作、掉队增援、点对点对穿）统一编码为自由空间上的目标分布 $\tilde{\phi}(q, t)$ 与可变遗忘率 $\lambda(t)$，通过带绝热边界的纯 Neumann 泊松势场驱动临界阻尼二阶质点，并由**精确欧氏球 SOCP**（单步制动核或闭式解析刹停曲线）构成安全滤波器。

---

## 2. 系统模型与全部任务输入

全部任务共享同一三维二阶有界加速度动力学（`heterogeneous_dual` 支持按组设置物理推力上限 $a_{\max, g}$）：

$$
\dot{p}_i = v_i, \qquad \dot{v}_i = a_i, \qquad \|a_i\|_2 \le a_{\max, i}, \qquad i = 1, \dots, N.
$$

核心方程不含 `k_f`、`k_v`、`κ`、`D`、`σ`、`α`、`u_max`、`tanh`、`clip`、`γ*`、MIQP 或迭代 rollout 式 Backup-CBF。任务输入仅包括：

- 自由空间 $\Omega_{\mathrm{free}} \subset \mathbb{R}^3$（由边界与障碍物 SDF 确定），特征尺度 $L_{\mathrm{dom}} = \mathrm{Vol}(\Omega_{\mathrm{free}})^{1/3}$；
- 安全间距 $d_{\mathrm{safe}}$、障碍净空半径 $r_{\mathrm{safe}}$、最大加速度 $a_{\max, i}$、控制周期 $dt$；
- 每组 $g$ 的归一化目标分布 $\tilde{\phi}_g(q, t) \ge 0$（$\int_{\Omega_{\mathrm{free}}} \tilde{\phi}_g\,dV = 1$）与遗忘率 $\lambda_g(t) \in [0, +\infty]$；
- 可选的零功率环流场 $v_{\mathrm{flux}, g}(p, t)$（严格正交于速度，不注入动能）。

由量纲唯一导出的物理尺度：

$$
\sigma = \frac{d_{\mathrm{safe}}}{2}, \qquad \omega_0 = \sqrt{\frac{a_{\max}}{L_{\mathrm{dom}}}}, \qquad c_{\mathrm{damp}} = 2\omega_0, \qquad F_{\mathrm{scale}} = a_{\max} L_{\mathrm{dom}}^2.
$$

---

## 3. 核心方程

### 3.1 守恒遗忘密度（任务统一源头）

$$
\dot{Z}_g = 1 - \lambda_g(t) Z_g, \quad Z_g(0) = 0, \qquad Z_g\,\partial_t \bar{\rho}_{\lambda, g} = \rho_g - \bar{\rho}_{\lambda, g}.
$$

离散采用质量严格守恒的后向欧拉更新（$\eta_k = dt / (Z^{k-1} + dt)$；$\lambda \ge 10^4$ 时取 $\eta_k = 1, Z = 0$）。$\lambda \to \infty$ 对应瞬时编队/穿越/换位；$\lambda = 0$ 对应各态历经搜索；$0 < \lambda < \infty$ 对应按权重比例的持续巡逻。

### 3.2 纯 Neumann 泊松势场

$$
-\Delta \psi_g = \tilde{\phi}_g - \bar{\rho}_{\lambda, g} \quad \text{in } \Omega_{\mathrm{free}}, \qquad \partial_n \psi_g = 0 \quad \text{on } \partial\Omega_{\mathrm{free}}, \qquad \int_{\Omega_{\mathrm{free}}} \psi_g\,dV = 0.
$$

数值上仅加 $10^{-8} I$ 规范钉扎以改善 CG 条件数（在梯度中抵消）。分布误差能量为 $E_g = \frac{1}{2}\int (\tilde{\phi}_g - \bar{\rho}_{\lambda, g})\psi_g\,dV \ge 0$。

### 3.3 保耗散临界阻尼标称动力学

先饱和保守驱动力，再减去阻尼项（防止强梯度淹没耗散）：

$$
f_{\mathrm{sat}, i} = f_{\mathrm{pois}, i} \cdot \min\!\left(1, \frac{a_{\max, i}}{\|f_{\mathrm{pois}, i}\|_2}\right), \qquad a_{\mathrm{nom}, i} = f_{\mathrm{sat}, i} + f_{\mathrm{gyro}, i} - 2\omega_0 v_i,
$$

其中 $f_{\mathrm{gyro}, i} \cdot v_i \equiv 0$。理想直线端速度 $v_{\mathrm{term}} = \frac{1}{2}\sqrt{a_{\max} L_{\mathrm{dom}}}$，单轴制动距离 $v_{\mathrm{term}}^2 / (2 a_{\max}) = L_{\mathrm{dom}} / 8$。

### 3.4 安全滤波器（唯一非 QP 约束是 `‖a_i‖₂ ≤ a_max,i` → 原生 SOCP）

目标函数为严格凸二次型 $\min \frac{1}{2}\sum_i \|a_i - a_{\mathrm{nom}, i}\|_2^2$；全部避碰/避障/墙面与可选 $\lambda_2$ 约束对 $a_i$ 均为**线性半空间**；仅执行器圆球 $\|a_i\|_2 \le a_{\max, i}$ 为二阶锥（**全系统唯一不满足 QP 的地方**）。目前 Python 端零额外依赖暂用解析雅可比 `SLSQP` 求解；工程部署可直接换用轻量原生二次目标 SOCP 求解器（如 `QOCO` / `Clarabel` / `ECOS`）。

提供两层零参数制动约束（均无 `α`、无 `1/v_c`、无 `0.55/0.85`）：

1. **Stage 5（单步成对/单障制动可行性核）**：要求下一拍满足 $h(t+dt) \ge v_c(t+dt)^2 / (2 a_{\mathrm{eff}})$，闭式半空间为
   $$
   n^\top a_{\mathrm{rel}} \ge \frac{v_c + \tfrac{1}{2}a_{\mathrm{eff}}dt - \sqrt{2a_{\mathrm{eff}}\max(h,0) - a_{\mathrm{eff}}v_c dt + \tfrac{1}{4}(a_{\mathrm{eff}}dt)^2}}{dt}.
   $$
   障碍/墙取 $a_{\mathrm{eff}} = a_{\max, i}$；机间取 $a_{\mathrm{eff}} = a_{\max, i} + a_{\max, j}$（分散式按 $a_{\max, i}/a_{\mathrm{eff}}$ 分担，耦合式用 $n^\top(a_i - a_j)$）。
2. **Stage 5b（闭式解析刹停曲线安全核 — 解决圆环内爆极限）**：定义零参数直线全刹停曲线
   $$
   t_i = \frac{\|v_i\|_2}{a_{\max, i}}, \qquad \tau = \min(t, t_i), \qquad p_i^{\mathrm{brk}}(t) = p_i + \tau v_i - \frac{1}{2}\tau^2 a_{\max, i}\hat{v}_i,
   $$
   要求全刹停全程满足 $\|p_i^{\mathrm{brk}}(t) - p_j^{\mathrm{brk}}(t)\|_2 \ge d_{\mathrm{safe}}$ 与 $d_{\mathrm{obs}}(p_i^{\mathrm{brk}}(t)) \ge r_{\mathrm{safe}}$。其对 $a_i$ 的雅可比处处 $C^1$ 连续、无 $1/v$ 奇异，且 $a_i^{\mathrm{brk}} = -a_{\max, i}\hat{v}_i$ 天然构成多机**联合**安全后备动作（本质上与 Backup-CBF 同族，但对双积分有闭式解析解，无需迭代 rollout 或 $\gamma^*$）。

---

## 4. 全场景统一实测结果（Stage 5：`passivity` + 单步制动核）

### 4.1 8 个主任务（分散式，`dt = 0.04 s`，合计 `56,025` 次 SOCP 调用全部 `0` 不可行）

| 场景 | $a_{\max}$ | infeas / calls | max_viol | d_min / d_safe | obs_min | v_max | 关键任务指标 |
|---|---:|---:|---:|---:|---:|---:|---|
| `narrow_passage` | 4.5 | **0 / 7014** | 0.000 | 0.600 / 0.60 | +0.015 | 3.16 | cross **14/14** (15.40s) |
| `maze_3d` | 4.5 | **0 / 8412** | 0.000 | 0.582 / 0.58 | 0.000 | 3.17 | cross **12/12** (27.64s) |
| `persistent_patrol` | 4.5 | **0 / 4505** | 0.000 | 0.681 / 0.68 | 0.000 | 3.18 | duty `[0.389, 0.195, 0.416]` |
| `grand_choreography` | 5.0 | **0 / 12618** | 0.000 | 0.650 / 0.65 | ∞ | 3.23 | E: `0.01690 → 0.00540` (min `0.00075`) |
| `ergodic_search` | 4.5 | **0 / 6012** | 0.000 | 0.680 / 0.68 | 0.000 | 2.82 | E: `0.02392 → 0.00069` |
| `heterogeneous_dual` | `[4.5, 2.5]` | **0 / 7714** | 0.000 | 0.686 / 0.66 | 0.000 | 2.76 | E: `0.01728 → 0.00627` |
| `herding_3d` | 4.5 | **0 / 3906** | 0.000 | 0.950 / 0.62 | ∞ | 2.81 | 羊群距目标 `6.21 → 1.42 m`, `6/10` |
| `dropout_join` | 4.5 | **0 / 5844** | 0.000 | 0.808 / 0.65 | ∞ | 1.85 | E: `0.00391 → 0.00051` |

### 4.2 迁移的扩展实验（原 Stage 3.2 / 3.3 → 同一 Stage 4c 内核）

- **未知 3D S-挡板迷宫（`stage5_ext.json`，4 个感知半径合计 `36,048` 次调用 `0` 不可行、`obs_min = 0.000`）**：
  - `R_sens = 2.0 m`：`0/9012`, `disc=99.0%`, `cross=11/12`, `d_min=0.580/0.58`
  - `R_sens = 3.0 m`：`0/9012`, `disc=100.0%`, `cross=12/12`, `d_min=0.580/0.58`
  - `R_sens = 4.5 m`：`0/9012`, `disc=100.0%`, `cross=12/12`, `d_min=0.714/0.58`
  - `oracle`：`0/9012`, `disc=100.0%`, `cross=12/12`, `d_min=0.582/0.58`
- **有限通信 Gossip 各态历经搜索**：
  - `R_comm = 2.5 m`：`14/6012` 不可行（`max_viol=14.96`, `d=0.68`, `obs=0.000`, `E: 0.02393 → 0.00052`）
  - `R_comm = 4.0 / 6.0 / global`：全部 **`0/6012`**，`E_final = 0.00074 / 0.00090 / 0.00066`
- **代数连通度 $\lambda_2(L) \ge 0.35$ CBF（`conn_gain = ω₀`）**：
  - `no_conn_cbf`：`conn=8.6%`, `lam2_min=0.000`, `0/6012`, `obs=0.000`
  - `with_lambda2_cbf`：`conn=68.5%`, `lam2_min=0.024`, `48/6012`, `d=0.674/0.68`, `obs=-0.003`（较旧版 `-0.118` 大幅改善，但仍与柱子冲突）

---

## 5. 对穿场景突破：圆环内爆定理与闭式刹停曲线（Stage 5 vs 5b）

### 5.1 为何单步成对制动（哪怕用联合 SOCP）仍会压扁圆环？

12 架直径 $d_{\mathrm{safe}}=0.72\text{ m}$ 的无人机排成圆环并排向圆心冲刺时，环的物理最小半径为 $R_{\min} = d_{\mathrm{safe}} / (2\sin(\pi/12)) = 1.391\text{ m}$。相邻两机连线近似切向，**环向收缩的真实最大法向减速度仅为 $2 a_{\max} \sin(\pi/N)$**（$N=12$ 时约为 $0.5176 a_{\max}$，即成对公式假设 $2 a_{\max}$ 的 **`25.88%`**——约为四分之一）。因此即使换成联合 SOCP，单步成对制动也晚踩刹车至 `t = 1.28 s`（`mean_R = 1.62 m < R_brake ≈ 2.18 m`），物理上已不可逆。

### 5.2 实测对比表

| 场景 | 方法 | mode | infeas / calls | max_viol | d_min / d_safe | obs_min | 真实终点误差 / 通过 |
|---|---|---|---:|---:|---:|---:|---|
| `antipodal_swap_curl` | S5 单步核 | `decentralized` | 95 / 4812 | 9.257 | 0.605 / 0.72 | ∞ | voxel gerr `0.401` |
| | S5 单步核 | `coupled` | 13 / 401 | 14.863 | 0.581 / 0.72 | ∞ | voxel gerr `0.341` |
| | **S5b 刹停曲线** | `decentralized` | 44 / 4812 | 4.391 | 0.718 / 0.72 | ∞ | voxel gerr `0.355` |
| | **S5b 刹停曲线** | **`coupled`** | **`0 / 401`** | **`0.000`** | **`0.720 / 0.72`** | ∞ | **连续 gerr `0.128 m` (max `0.178`)** |
| `antipodal_swap_nocurl` | S5 单步核 | `decentralized` | 169 / 4812 | 9.097 | 0.568 / 0.72 | ∞ | voxel gerr `0.337` |
| | S5 单步核 | `coupled` | 24 / 401 | 26.560 | **0.223 / 0.72** | ∞ | voxel gerr `0.313` |
| | S5b 刹停曲线 | `decentralized` | 92 / 4812 | 9.791 | 0.716 / 0.72 | ∞ | voxel gerr `0.373` |
| | S5b 刹停曲线 | `coupled` | `5 / 401` | 3.251 | 0.716 / 0.72 | ∞ | 连续 gerr `0.126 m` (max `0.175`) |
| `crossing_14_a3.2` | S5 单步核 | `decentralized` | 186 / 5614 | 8.387 | 0.600 / 0.72 | ∞ | voxel gerr `0.261` |
| | S5 单步核 | `coupled` | 25 / 401 | 24.081 | **0.214 / 0.72** | ∞ | voxel gerr `0.325` |
| | S5b 刹停曲线 | `decentralized` | 54 / 5614 | 0.996 | 0.720 / 0.72 | ∞ | voxel gerr `0.253` |
| | **S5b 刹停曲线** | **`coupled`** | **`0 / 401`** | **`0.000`** | **`0.720 / 0.72`** | ∞ | **连续 gerr `0.082 m` (max `0.130`)** |
| `narrow_passage` | S5b 刹停曲线 | `decentralized` / **`coupled`** | 1/7014 / **`0/501`** | 0.053 / **`0.000`** | 0.617 / **`0.603`** | +0.017 | **14/14** (15.40s) |
| `maze_3d` | S5b 刹停曲线 | `decentralized` / **`coupled`** | 5/8412 / **`0/701`** | 0.052 / **`0.000`** | 0.611 / **`0.610`** | +0.040 | **12/12** (27.64s) |

*(注：Stage 5b 刹停曲线的连续终点误差直接对精确目标点计算；S5b 在 `antipodal_swap_curl` 与 `crossing_14_a3.2` 上自动错层穿过 `min_mean_R = 0.803 m` 与 `0.835 m`。`narrow_passage | coupled`、`maze_3d | coupled`、`antipodal_swap_curl | coupled`、`crossing_14_a3.2 | coupled` 合计 `2,004` 步联合 SOCP 全部 `0` 不可行、`0.00000` 违约。)*

---

## 6. 集中式统一总表（Stage 5b + 5c：同一套零启发式 `coupled` 解析刹停曲线 SOCP）

全部 20 次运行（10 个主场景 + 4 个未知迷宫 + 4 个 Gossip 搜索 + 2 个连通度对比）共 **`11,770` 步联合 SOCP 全部 `0` 不可行、`0.000` 求解违约**：

| 场景（来源） | infeas / calls | d_min / d_safe | obs_min | 关键任务指标 |
|---|---:|---:|---:|---|
| `narrow_passage` (5b) | **0 / 501** | 0.603 / 0.60 | +0.017 | cross **14/14** (15.40s) |
| `maze_3d` (5b) | **0 / 701** | 0.610 / 0.58 | +0.040 | cross **12/12** (27.64s) |
| `antipodal_swap_curl` (5b) | **0 / 401** | 0.720 / 0.72 | ∞ | 连续 gerr **0.128 m** (max 0.178) |
| `crossing_14_a3.2` (5b) | **0 / 401** | 0.720 / 0.72 | ∞ | 连续 gerr **0.082 m** (max 0.130) |
| `persistent_patrol` (5c) | **0 / 901** | 0.826 / 0.68 | +0.006 | duty `[0.532, 0.114, 0.354]` |
| `grand_choreography` (5c) | **0 / 701** | 0.662 / 0.65 | ∞ | E: `0.01690 → 0.00506` |
| `ergodic_search` (5c) | **0 / 501** | 0.680 / 0.68 | 0.000 | E: `0.02392 → 0.00057` |
| `heterogeneous_dual` (5c) | **0 / 551** | 0.680 / 0.66 | +0.005 | E: `0.01728 → 0.00656` |
| `herding_3d` (5c) | **0 / 651** | 0.950 / 0.62 | ∞ | 羊群 `6.21 → 1.42 m`, `6/10` |
| `dropout_join` (5c) | **0 / 451** | 0.808 / 0.65 | ∞ | E: `0.00391 → 0.00051` |
| `unknown_maze` `R2.0 / 3.0 / 4.5 / ∞` (5c) | **0 / 3004** | 0.583–0.610 / 0.58 | `-0.003` / +0.005 / +0.025 / +0.040 | `11/12` / `12/12` / `12/12` / `12/12` |
| `gossip` `R2.5 / 4.0 / 6.0 / ∞` (5c) | **0 / 2004** | 0.680–0.852 / 0.68 | `-0.003` / +0.001 / `-0.000` / +0.001 | E_final `0.00106 / 0.00082 / 0.00103 / 0.00068` |
| `connectivity` `no / global λ₂` (5c) | **0 / 1002** | 0.714 / 0.850 | +0.001 / `-0.001` | conn `8.6% → 85.4%` (`lam2_min=0.017`) |

*(注：另有极端消融 `antipodal_swap_nocurl` 零环流绝对对称下在 5b `coupled` 出现 `5/401` 步、`4 mm` 级线性化回落，未计入上述 20 次运行。)*

---

## 7. 分布式边共识 ADMM 验证（Stage 6：固定 `ρ = 1.0` 冷启动）

将 S5b/5c 的集中式 `3N` 变量安全滤波器拆解为仅邻机通信的边共识 ADMM（单机 3 变量圆球+墙投影；成对边 6 维闭式半空间投影；邻机对偶账本更新）。以下为 4 个最难场景在 `K_max ∈ {20, 50, 200}` 下与集中式 SLSQP 的直接对比（上游场仍共用全局泊松势场，安全层完全分布式）：

| 场景 | 求解器 / `K_max` | active / calls | mean/max iters (cap) | viol>1e-3 (max) | d_min / d_safe | obs_min | 结果 | wall_s |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `antipodal_swap_curl` | SLSQP（集中式） | — / 401 | — | 0 (0.00000) | 0.720 / 0.72 | ∞ | gerr `0.128 m` | 18.6 |
| | ADMM `K=20` / `50` | 27 / 26 | 20.0 / 48.8 (26/25) | 22 (`0.412`) / 20 (`0.128`) | 0.720 / 0.720 | ∞ | gerr `0.134 / 0.127` | 25.0 / 20.5 |
| | **ADMM `K=200`** | **25 / 401** | 155.6 / 200 (5) | **0 (`0.00009`)** | **0.720 / 0.72** | ∞ | **gerr `0.128 m`** | **17.6** |
| `crossing_14_a3.2` | SLSQP（集中式） | — / 401 | — | 0 (0.00000) | 0.720 / 0.72 | ∞ | gerr `0.082 m` | 19.8 |
| | ADMM `K=20` / `50` | 69 / 67 | 19.9 / 46.5 (68/48) | 42 (`0.673`) / 33 (`1.120`) | 0.720 / 0.719 | ∞ | gerr `0.079 / 0.073` | 18.3 / 20.6 |
| | **ADMM `K=200`** | **73 / 401** | 100.2 / 200 (12) | 3 (`0.00960`) | **0.720 / 0.72** | ∞ | **gerr `0.081 m`** | **19.6** |
| `narrow_passage` | SLSQP（集中式） | — / 501 | — | 0 (0.00000) | 0.603 / 0.60 | +0.017 | **14/14** (15.4s) | 14.8 |
| | ADMM `K=20` / `50` | 32 / 32 | 18.8 / 34.1 (24/11) | 11 (`0.235`) / 3 (`0.010`) | 0.603 / 0.603 | +0.017 | **14/14** | **6.5 / 6.7** |
| | **ADMM `K=200`** | **32 / 501** | **40.5 / 107 (0)** | **0 (`0.00009`)** | **0.603 / 0.60** | **+0.017** | **14/14** | **7.5** |
| `maze_3d` | SLSQP（集中式） | — / 701 | — | 0 (0.00000) | 0.610 / 0.58 | +0.040 | **12/12** (27.64s) | 20.2 |
| | ADMM `K=20` / `50` | 17 / 18 | 18.4 / 38.9 (14/11) | 11 (`0.355`) / 7 (`0.162`) | 0.612 / 0.611 | +0.040 | **12/12** | **11.0 / 10.3** |
| | **ADMM `K=200`** | **18 / 701** | 103.6 / 200 (5) | 5 (`0.03813`) | **0.610 / 0.58** | **+0.040** | **12/12** | **10.2** |

关键观察：绝大多数控制拍（如 `maze_3d` 仅 `18/701` 拍、`antipodal_swap_curl` 仅 `25/401` 拍）的独立本地投影已满足全部成对约束，**无需任何通信回合**；一旦需要协同协商，`K=200`（固定 `ρ=1.0` 冷启动）即可与集中式 SLSQP 达到毫米级一致的轨迹与任务结果，且在带障场景（`narrow_passage`、`maze_3d`）耗时直接减半。

---

## 8. 端到端全分布式零启发式验证（Stage 7：Gossip 局部 PDE + ADMM `R_comm` 安全层）

控制回路内彻底移除中心服务器：每架机仅维护自身 `ρ̄_i` 并与 `R_comm` 内同组邻居做 1-hop Gossip 平均、各自求解局部纯 Neumann 泊松 PDE，安全层仅在 `R_comm` 内连边做边共识 ADMM（`K_max=200, ρ=1.0`, 网格 `(18,18,10)`）。

| 场景 | `R_comm` | deg / comps | `missed_pairs` | act / it (cap) | viol>1e-3 (max) | d_min / d_safe | obs_min | 任务结果 | wall_s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `ergodic_search` | 2.5 | 1.2 / 12 (6.37) | 1306 | 10 / 19.9 (0) | **0** (`0.00007`) | 0.680 / 0.68 | `-0.003` | E: `0.0239 → 0.00106` | 25.4 |
| `ergodic_search` | 4.0 | 2.9 / 7 (2.61) | 47 | **0** / 0.0 (0) | **0** (`0.00000`) | 0.852 / 0.68 | +0.001 | E: `0.0239 → 0.00082` | 22.1 |
| `ergodic_search` | 6.0 | 4.3 / 2 (1.02) | **0** | **0** / 0.0 (0) | **0** (`0.00000`) | 0.722 / 0.68 | `-0.000` | E: `0.0239 → 0.00103` | 21.3 |
| `narrow_passage` | 4.0 | 10.9 / 3 (1.08) | 129 | 8 / 122.9 (3) | **4 (`34.154`)** | 0.645 / 0.60 | **`-0.027`** | **14/14** (`t=5.72s`) | 43.4 |
| `maze_3d` | 4.5 | 9.8 / 1 (1.00) | 252 | 17 / 23.5 (0) | **0** (`0.00004`) | 0.580 / 0.58 | +0.010 | **12/12** (`t=10.44s`) | 38.1 |
| `antipodal_swap_curl` | 4.0 | 4.5 / 1 (1.00) | 303 | 25 / 155.6 (5) | **0** (`0.00009`) | **0.720 / 0.72** | ∞ | gerr **`0.128 m`** | 27.8 |

*(注：`missed_pairs` 按保守制动包围半径 `d_safe + (‖v_i‖+‖v_j‖)t_max + 0.5(a_i+a_j)dt(t_max+dt) + 0.25` 统计，`R_comm=4.0–4.5 m` 小于该最坏包围值约 `5.7 m`，因此计入非零值；但全 6 组 `d_min` 均满足 `≥ d_safe`。`narrow_passage` 在 `(18,18,10)` 粗网格与局部 Gossip 抢门下仅用 `5.72 s` 即全员过门，伴随 `4` 拍 `local_cons`/ADMM 违约与 `2.7 cm` 擦门边缘。)*

---

## 9. C 原生 QOCO 求解器、ADMM 热启动、`O(dt²)` 精确裕度与全局保守缩放（Stage 8）

详见 [stage8_qoco_warm_exact.py](../legacy/stage8_qoco_warm_exact.py) 与 [stage8_summary.json](../outputs/stage8/stage8_summary.json)（均基于 13 点静态障采样与精确 ZOH `η_k`）：

- **8A — C 原生 `QOCO 0.3.2` vs SciPy `SLSQP`（集中式耦合 SOCP）**：物理结果 4 位小数完全一致，4 组均 `0` 不可行、`0.00000` 违约。单次活跃求解：`narrow_passage` `0.18 → 0.14 ms`（`14/14`）、`maze_3d` `0.26 → 0.16 ms`（`11/12` — 精确 ZOH 下 1 架 28s 内未完）、`antipodal_swap_curl` `0.69 → 0.50 ms`（`d=0.7200`, `gerr=0.014 m`）、`crossing_14_a3.2` `0.70 → 0.98 ms`（`d=0.7200`, `gerr=0.023 m`，Python 端每步重建 CSC 矩阵开销占主）。
- **8B — ADMM 跨拍热启动（`warm` vs `cold`，局部投影改调 C `QOCO`）**：热启动将两场对穿的触顶步数均**减半**（`antipodal_swap_curl`: `cap 14 → 7`, `viol>1e-3: 2 → 1`, `max: 0.00831 → 0.00213`, `gerr=0.014 m`；`crossing_14_a3.2`: `cap 12 → 7`, `mean_it: 95.7 → 90.2`, `viol>1e-3: 2 → 2`, `max: 0.00689 → 0.01689`, `gerr=0.023 m`）；带障场景本就 `cap=0`（`narrow_passage` `73.6 → 70.1`、`maze_3d` `30.4 → 30.0`）。固定 `ρ=1.0` 下仍未将对穿 `cap` 完全清零。
- **8C — 零启发式精确 `O(dt²)` 物理裕度（`e_obs = ½a_max dt²`, `e_pair = ½(a_i+a_j)dt²`）**：彻底消除此前全部 `1–4 mm` 离散擦边：
  - `unknown_maze R2.0`：`obs_min: -0.0032 → +0.0004`（`0/751`, `d=0.5998`）；
  - `gossip R2.5`：`obs_min: -0.0031 → +0.0002`（`0/501`, `d=0.6872`）；
  - `S7 ergodic_search R=2.5 (warm)`：`obs_min: -0.0031 → +0.0002`（`cap=0, viol=0.00008, d=0.6872`）；
  - `antipodal_swap_nocurl`：`d_min: 0.7179 → 0.7248 / 0.72`（`inf=1/401` 仍因零环流绝对对称）。
- **8D — `local_sat` vs 全局严格保守 `s_glob(t)`（`∇×f ≡ 0`，冻结势场严格 `Ḣ = −2ω₀‖v‖² ≤ 0`）**：单一尖峰即把全域推力压至 `mean_s = 0.08–0.15`，导致 `narrow_passage` 降为 `12/14`（`v=2.05`）、`maze_3d` 降为 `5/12`（`v=1.48`）、`antipodal_swap_curl` 停滞至 `gerr=4.464 m`（`v=0.30`）；仅平滑圆环 `grand_choreography` 保持 `mean_s=0.86`。定量证明 `s_glob` 仅适合平滑目标分布的理论充分条件，尖峰任务仍应采用 `local_sat`。

---

## 10. 诚实的剩余边界与下一步

1. **离散步/线性化与已修复的双端点采样 bug**：`unknown_maze R2.0`、`gossip R2.5`、`with_global_lambda2` 此前出现的 `1–3 mm` 轻微擦边经 Stage 8C 的 `O(dt²)` 物理裕度已推正至 `≥ +0.0002`（`with_global_lambda2` 尚未在 `dt2=1` 下复测，最低 `λ₂ = 0.017 < 0.35`）。Stage 7 `narrow_passage` 原先的 `4` 拍违约经 `13` 点采样与精确 ZOH `η_k` 修复后已清零（`cap=0, viol=0, obs=0.000, 14/14`）；`maze_3d` 在精确 ZOH 下集中式 `28s` 为 `11/12`、Stage 7 `R=4.5` 为 `12/12`。
2. **ADMM 截断与通信范围条件**：热启动 + 固定 `ρ=1.0` 将对穿 `cap` 减半至 `7` 拍（`max=0.00213 / 0.01689`，机距均 `0.7200/0.72`），彻底清零需结合自适应 `ρ` 或更高上限；有限通信下对头满刹停严格零漏检的主项条件为 `R_comm ≥ d_safe + v_term² / a_max = d_safe + L_dom / 4`（详见 [proofs.md](proofs.md) 命题 4.4(c)）。
3. **零环流极端对称**：`antipodal_swap_nocurl` 在精确 ZOH 下集中式 `QOCO` 仍有 `1/401` 步不可行（`dt2=1` 下 `d_min = 0.7248/0.72`）。
4. **核心证明、零回退升级与外部基线**：4 条核心命题及 `N_sqrtConc_sat` / `exact_stop_curve.hpp` 已写入 [proofs.md](proofs.md)。

---

## 11. 零回退精确连续 SOCP 与外部基线对照（2026-12-23，C++20）

- **零回退验证（[cpp/include/hg/exact_stop_curve.hpp](../cpp/include/hg/exact_stop_curve.hpp)）**：以闭式三次导数求根（四次机间距离）+ 1-Lipschitz 凸障碍分支定界 + `a_brk` 切面刷新割平面替代 13 点采样。在 34 种子 × 5 场景 = **`170` 次运行（`93,670` 控制步）** 中实现 **`tot_inf = 0`、`tot_bis = 0`**（仅 `8` 步触发 `a_brk` 切面刷新），全局连续余量下界为 `pair = -0.0100 mm`、`obs = -0.0095 mm`、`wall = -0.0295 mm`，`NP@7.2s = 34/34`、`MZ@19.36s = 34/34`、`CR_over_max = 0.0097 m`；此前 `antipodal_swap_nocurl` 的 `1/401` 回退与 `-2.82 mm` 步间微凹已消除。
- **外部基线对照（[docs/baselines.md](baselines.md)、[cpp/include/hg/baselines.hpp](../cpp/include/hg/baselines.hpp)、[cpp/src/hg_baselines_main.cpp](../cpp/src/hg_baselines_main.cpp)、[outputs/cpp_baselines/summary.json](../outputs/cpp_baselines/summary.json)，`109` 行）**：在同一三维二阶欧氏球动力学、同一连续步间审计器下对照 11 篇 Crossref 核验权威方法：`CBF-2017`、`HOCBF-2022`、`BackupCBF-2021`、`ORCA-3D`（含 `τ` 与 `τ_trk` 扫描）、`BVC-3D`、`APF-1986`、`Flock-2006`、`HEDAC-2017`、`SMC-2011`、`Lloyd-CVT` 与 `Strömbom-2014`。完整数据与诚实优劣分析见 [baselines.md](baselines.md)。
