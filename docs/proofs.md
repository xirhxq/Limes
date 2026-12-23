# Una 核心命题形式化证明草稿（arXiv 预备版；前代号 HolyGrail2027）

> **定位与边界说明**：本文档针对 [theory-note.md](./theory-note.md) 与实际参考实现中的 4 个核心数学命题给出可核验的证明草稿，严格区分：
> 1. **严格定理（Exact Theorem）**：在明示假设下无近似成立的结论；
> 2. **证明概要 / 条件化推论（Sketch / Conditional Corollary）**：需要额外正则性或忽略次要耦合项才成立的结论；
> 3. **未证缺口与离散误差（Gaps & Discrete-Time Errors）**：理论与实现之间的精确偏差，不以“显然”掩盖。
>
> 对照源码：[hg/field.py](../hg/field.py)、[hg/tasks.py](../hg/tasks.py)、[stage4_zero_heuristic.py](../legacy/stage4_zero_heuristic.py)、[stage4b_viability.py](../legacy/stage4b_viability.py)、[stage4c_clean_physics.py](../legacy/stage4c_clean_physics.py)、[stage5_unified_socp.py](../legacy/stage5_unified_socp.py)、[stage5b_stop_curve_swap.py](../legacy/stage5b_stop_curve_swap.py)、[stage5c_all_coupled_stopcurve.py](../legacy/stage5c_all_coupled_stopcurve.py)、[stage7_full_distributed.py](../legacy/stage7_full_distributed.py)、[stage33_distributed_and_conn.py](../legacy/stage33_distributed_and_conn.py)。

---

## 0. 符号与系统模型

考虑 $N$ 架三维二阶质点无人机，状态为 $p_i(t), v_i(t) \in \mathbb{R}^3$，加速度受欧氏球约束：

$$
\dot{p}_i = v_i, \qquad \dot{v}_i = a_i, \qquad \|a_i\|_2 \le a_{\max, i}, \qquad i = 1, \dots, N.
$$

自由空间为 $\Omega_{\mathrm{free}} \subset \mathbb{R}^3$，特征尺度 $L_{\mathrm{dom}} = \mathrm{Vol}(\Omega_{\mathrm{free}})^{1/3}$。无启发式物理派生量为（见 [stage4c_clean_physics.py:74-78](../legacy/stage4c_clean_physics.py#L76-L80)、[stage5_unified_socp.py:200-202](../legacy/stage5_unified_socp.py#L202-L204)）：

$$
\sigma = \frac{d_{\mathrm{safe}}}{2}, \qquad \omega_0 = \sqrt{\frac{a_{\max}}{L_{\mathrm{dom}}}}, \qquad c_{\mathrm{damp}} = 2\omega_0, \qquad F_{\mathrm{scale}} = a_{\max} L_{\mathrm{dom}}^2.
$$

---

## 命题 1：时变遗忘记忆核、非负性与质量守恒

### 1.1 连续时间系统与假设

**假设 A1**：$\lambda : [0, \infty) \to [0, \infty)$ 为可测且局部可积函数，定义 $\Lambda(t) = \int_0^t \lambda(u)\,du$。瞬时占用密度 $\rho : \Omega_{\mathrm{free}} \times [0, \infty) \to \mathbb{R}$ 满足：对 a.e. $s \ge 0$，$\rho(q, s) \ge 0$ a.e. $q \in \Omega_{\mathrm{free}}$，$\int_{\Omega_{\mathrm{free}}} \rho(q, s)\,dq = 1$，且对 a.e. $q$ 有 $s \mapsto \rho(q, s) \in L^1_{\mathrm{loc}}([0, \infty))$。

考虑耦合常微分方程（[theory-note.md:43](./theory-note.md#L43)、[hg/field.py:4](../hg/field.py#L4)）：

$$
\dot{Z}(t) = 1 - \lambda(t) Z(t), \quad Z(0) = 0; \qquad Z(t)\,\partial_t \bar{\rho}_{\lambda}(q, t) = \rho(q, t) - \bar{\rho}_{\lambda}(q, t), \quad t > 0.
$$

（注：多组任务下对每组 $g$ 独立成立，此处略去下标 $g$。）

### 1.2 严格定理（连续时间）

**定理 1（积分核表示、守恒性与极限行为）**：在假设 A1 下：

1. **正归一化核表示**：对所有 $t > 0$，存在唯一绝对连续解 $Z(t) > 0$ 与权重核
   $$
   w(t, s) := \exp\!\left(-\int_s^t \lambda(u)\,du\right) \in (0, 1], \qquad 0 \le s \le t,
   $$
   使得
   $$
   Z(t) = \int_0^t w(t, s)\,ds, \qquad \bar{\rho}_{\lambda}(q, t) = \frac{1}{Z(t)}\int_0^t w(t, s)\,\rho(q, s)\,ds = \int_0^t K(t, s)\,\rho(q, s)\,ds,
   $$
   其中 $K(t, s) := w(t, s)/Z(t) > 0$ 满足归一化条件 $\int_0^t K(t, s)\,ds = 1$，且该公式是满足 $\lim_{t \to 0^+} Z(t)\bar{\rho}_{\lambda}(q, t) = 0$ 的唯一 Carathéodory 解（由于 $Z(0)=0$，方程在 $t=0$ 处奇异；若 $\rho(q,\cdot)$ 在 $0$ 处连续，则 $\lim_{t\to 0^+}\bar{\rho}_\lambda(q,t)=\rho(q,0)$）。
2. **非负性与质量严格守恒**：对所有 $t > 0$，有 $\bar{\rho}_{\lambda}(q, t) \ge 0$ a.e. $q \in \Omega_{\mathrm{free}}$，且
   $$
   \int_{\Omega_{\mathrm{free}}} \bar{\rho}_{\lambda}(q, t)\,dq = 1.
   $$
3. **特例与 $\lambda \to +\infty$ 极限**：
   - 当 $\lambda(t) \equiv 0$ 时，$w(t, s) \equiv 1$，$Z(t) = t$，$\bar{\rho}_0(q, t) = \frac{1}{t}\int_0^t \rho(q, s)\,ds$（精确各态历经时间平均）；
   - 当 $\lambda(t) \equiv \lambda \in (0, \infty)$ 为常数时，$w(t, s) = e^{-\lambda(t-s)}$，$Z(t) = (1 - e^{-\lambda t})/\lambda$，且对任意固定 $t > 0$：
     - 若 $s \mapsto \rho(q, s)$ 在 $s = t$ 处左连续，则 $\lim_{\lambda \to +\infty} \bar{\rho}_{\lambda}(q, t) = \rho(q, t)$；
     - 若 $s \mapsto \rho(\cdot, s)$ 在 $s = t$ 处 $L^1(\Omega_{\mathrm{free}})$ 左连续，则 $\lim_{\lambda \to +\infty} \|\bar{\rho}_{\lambda}(\cdot, t) - \rho(\cdot, t)\|_{L^1(\Omega_{\mathrm{free}})} = 0$。

**证明**：

1. 令积分因子为 $e^{\Lambda(t)}$。因 $\lambda \in L^1_{\mathrm{loc}}([0,\infty))$，函数 $e^{\Lambda(t)}$ 绝对连续且严格正。对 $\dot{Z} + \lambda(t) Z = 1$ 两端乘以 $e^{\Lambda(t)}$ 得
   $$
   \frac{d}{dt}\big(e^{\Lambda(t)} Z(t)\big) = e^{\Lambda(t)} \quad \text{a.e. } t > 0.
   $$
   利用 $Z(0) = 0$ 在 $[0, t]$ 上积分，再除以 $e^{\Lambda(t)}$：
   $$
   Z(t) = \int_0^t e^{-(\Lambda(t)-\Lambda(s))}\,ds = \int_0^t w(t, s)\,ds.
   $$
   由于 $w(t, s) > 0$，对所有 $t > 0$ 必有 $Z(t) > 0$。再对密度方程两端乘以 $e^{\Lambda(t)}$，利用 $\dot{Z} + \lambda Z = 1$：
   $$
   \frac{d}{dt}\big(e^{\Lambda(t)} Z(t)\,\bar{\rho}_{\lambda}(q, t)\big) = e^{\Lambda(t)}(\dot{Z} + \lambda Z)\bar{\rho}_{\lambda} + e^{\Lambda(t)} Z\,\partial_t\bar{\rho}_{\lambda} = e^{\Lambda(t)}\big(\bar{\rho}_{\lambda} + \rho - \bar{\rho}_{\lambda}\big) = e^{\Lambda(t)}\rho(q, t).
   $$
   由边界条件 $\lim_{t \to 0^+} Z(t)\bar{\rho}_{\lambda}(q, t) = 0$ 在 $[0, t]$ 上积分并除以 $e^{\Lambda(t)} Z(t)$，即得 $\bar{\rho}_{\lambda}(q, t) = \frac{1}{Z(t)}\int_0^t w(t, s)\rho(q, s)\,ds$。核归一化直接来自 $\int_0^t K(t,s)\,ds = \frac{1}{Z(t)}\int_0^t w(t,s)\,ds = 1$。唯一性由齐次方程 $\frac{d}{dt}(e^{\Lambda(t)} Z(t) \delta\rho) = 0$ 及 $\lim_{t\to 0^+} Z(t)\delta\rho(t) = 0$ 直接推出。
   若 $\rho(q, \cdot)$ 在 $0$ 连续，则 $|\bar{\rho}_\lambda(q,t) - \rho(q,0)| \le \int_0^t K(t,s)|\rho(q,s)-\rho(q,0)|\,ds \le \sup_{s\in[0,t]}|\rho(q,s)-\rho(q,0)| \to 0$。

2. 因 $K(t, s) > 0$ 且 $\rho(q, s) \ge 0$ a.e.，故 $\bar{\rho}_{\lambda}(q, t) \ge 0$ a.e.。由 Tonelli 定理（非负可测函数交换积分次序）：
   $$
   \int_{\Omega_{\mathrm{free}}} \bar{\rho}_{\lambda}(q, t)\,dq = \int_0^t K(t, s)\left(\int_{\Omega_{\mathrm{free}}} \rho(q, s)\,dq\right)ds = \int_0^t K(t, s)\cdot 1\,ds = 1.
   $$

3. 常值 $\lambda = 0$ 与 $\lambda > 0$ 直接代入即得。对常值 $\lambda > 0$ 及任意固定 $t > 0$、$\delta \in (0, t)$，核在旧历史 $[0, t-\delta]$ 上的尾质量满足
   $$
   \int_0^{t-\delta} K_{\lambda}(t, s)\,ds = \frac{\int_0^{t-\delta} e^{-\lambda(t-s)}\,ds}{(1 - e^{-\lambda t})/\lambda} = \frac{e^{-\lambda\delta} - e^{-\lambda t}}{1 - e^{-\lambda t}} \xrightarrow{\lambda \to +\infty} 0.
   $$
   若 $\rho(q, \cdot)$ 在 $t$ 左连续（且有界，或仅在 $[0, t]$ 可积），把误差拆成两段：
   $$
   |\bar{\rho}_{\lambda}(q, t) - \rho(q, t)| \le \frac{\lambda e^{-\lambda\delta}}{1 - e^{-\lambda t}} \int_0^{t-\delta} |\rho(q, s) - \rho(q, t)|\,ds + \sup_{s \in [t-\delta, t]} |\rho(q, s) - \rho(q, t)|.
   $$
   先取足够小 $\delta$ 使第二项 $<\varepsilon$，再令 $\lambda \to +\infty$（利用 $\lambda e^{-\lambda\delta} \to 0$ 与 $\rho(q,\cdot) \in L^1([0,t])$），第一项趋于 $0$。对 $L^1(\Omega_{\mathrm{free}})$ 左连续情形将绝对值换为 $\|\cdot\|_{L^1(\Omega_{\mathrm{free}})}$ 并用 Minkowski 积分不等式同理得证。$\blacksquare$

### 1.3 离散后向欧拉格式、质量守恒与 `hg/field.py` 的 $O(dt)$ 失配审计

对照 [hg/field.py:369-392](../hg/field.py#L369-L392)（`ForgettingMemory.update`），设步长 $dt > 0$，第 $k$ 步输入离散密度 $\rho^k$ 与常值参数 $\lambda_k$：

- **$k = 0$**：$\bar{\rho}^0 = \rho^0$；
  $$
  Z^0 = \begin{cases} 0, & \lambda_0 > 10^4, \\ dt, & \lambda_0 \le 0, \\ (1 - e^{-\lambda_0 dt})/\lambda_0, & 0 < \lambda_0 \le 10^4. \end{cases}
  $$
- **$k \ge 1$**：
  - 若 $\lambda_k \ge 10^4$：$\eta_k = 1$，$Z^k = 0$，$\bar{\rho}^k = \rho^k$；
  - 若 $\lambda_k < 10^4$：
    $$
    \eta_k = \frac{dt}{Z^{k-1} + dt}, \qquad Z^k = \begin{cases} Z^{k-1} + dt, & \lambda_k \le 0, \\ Z^{k-1} e^{-\lambda_k dt} + \dfrac{1 - e^{-\lambda_k dt}}{\lambda_k}, & 0 < \lambda_k < 10^4, \end{cases}
    $$
    并更新 $\bar{\rho}^k = (1 - \eta_k)\bar{\rho}^{k-1} + \eta_k \rho^k$。

**命题 1b（离散非负性与精确质量守恒 — 严格成立）**：若每个 $\rho^k$ 在自由体素集合 $\mathcal{V}_{\mathrm{free}}$ 上满足 $\rho^k \ge 0$ 且 $\sum_{q \in \mathcal{V}_{\mathrm{free}}} \rho^k(q)\,\Delta V = 1$，则由归纳法有 $Z^k \ge 0$、$\eta_k \in (0, 1]$，故 $\bar{\rho}^k$ 是 $\bar{\rho}^{k-1}$ 与 $\rho^k$ 的**精确凸组合**，从而对所有 $k \ge 0$：

$$
\bar{\rho}^k(q) \ge 0, \qquad \sum_{q \in \mathcal{V}_{\mathrm{free}}} \bar{\rho}^k(q)\,\Delta V = (1 - \eta_k)\sum \bar{\rho}^{k-1}\Delta V + \eta_k \sum \rho^k\Delta V = 1
$$

（在双精度浮点舍入误差内成立；代码 [hg/field.py:238-257](../hg/field.py#L238-L257) 的 `deposit_agents` 在 `positions.shape[0] == 0` 时返回单位质量的均匀密度，非空时对每个智能体核显式除以 `s = sum(k) * dV`——仅当局部体素核积分退化至 `s <= 1e-15` 被跳过时才会导致离散质量 `< 1`）。

**重要实现审计（`eta_k` 与 `Z_k` 指数更新之间的失配）**：
代码中的 `Z^k` 更新采用分段常值 $\lambda_k$ 下的**精确零阶保持（ZOH）指数解**，而 $\eta_k = \frac{dt}{Z^{k-1}+dt}$ 对应将 $Z\partial_t\bar{\rho}=\rho-\bar{\rho}$ 中的 $Z$ 滞后冻结于 $Z^{k-1}$ 后的后向欧拉格式 $(Z^{k-1}+dt)\bar{\rho}^k = Z^{k-1}\bar{\rho}^{k-1} + dt\,\rho^k$。若在同一区间 $[t_{k-1}, t_k]$ 内取分段常值 $\rho(t)\equiv\rho^k$ 与 $\lambda(t)\equiv\lambda_k$，则精确 ZOH 混合权重应为

$$
\eta_k^{\mathrm{exact}} = \frac{(1 - e^{-\lambda_k dt})/\lambda_k}{Z^k} = 1 - \frac{e^{-\lambda_k dt} Z^{k-1}}{Z^k}.
$$

两者比较如下：

1. **$\lambda_k = 0$**：$Z^k = Z^{k-1} + dt$，此时 $\eta_k = \frac{dt}{Z^k} = \eta_k^{\mathrm{exact}}$ **完全一致（零误差）**。
2. **$\lambda_k \in (0, 10^4)$ 时的严格符号与小步长阶数**：记 $x = \lambda_k dt > 0$，通分得
   $$
   \eta_k^{\mathrm{exact}} - \eta_k = \frac{(1 - e^{-x})(Z^{k-1} + dt) - x\big(Z^{k-1} e^{-x} + (1 - e^{-x})/\lambda_k\big)}{\lambda_k Z^k (Z^{k-1} + dt)} = \frac{Z^{k-1}\big(1 - e^{-x} - x e^{-x}\big)}{\lambda_k Z^k (Z^{k-1} + dt)}.
   $$
   由 $e^x > 1 + x$（$x > 0$）得 $1 - e^{-x} - x e^{-x} = e^{-x}(e^x - 1 - x) > 0$；故当 $Z^{k-1} > 0$ 且 $0 < \lambda_k < 10^4$ 时必有 $\eta_k^{\mathrm{exact}} - \eta_k > 0$ 严格成立（若上一步 $\lambda_{k-1} \ge 10^4$ 使 $Z^{k-1} = 0$，则两者均为 $1$，差为 $0$）。在小步长 $x = \lambda_k dt \ll 1$ 下，由 $\frac{1 - x + x^2/2}{1 - x/2 + x^2/6} = 1 - \frac{x}{2} + O(x^2)$ 得单步失配
   $$
   \eta_k^{\mathrm{exact}} - \eta_k = \frac{\lambda_k Z^{k-1}\,dt^2}{2(Z^{k-1} + dt)^2} + O\!\left(\frac{\lambda_k^2 Z^{k-1}\,dt^3}{(Z^{k-1}+dt)^2}\right).
   $$
   - 启动暂态（$Z^{k-1} \sim dt$）：单步失配为 $O(\lambda_k dt)$（如 $k=1$ 时约为 $\frac{1}{8}\lambda_k dt$）；
   - 稳态（$Z^{k-1} = 1/\lambda_k$，固定 $\lambda = O(1)$）：单步失配为 $\frac{1}{2}(\lambda dt)^2 + O((\lambda dt)^3)$（累计 $T/dt$ 步的全局偏差为 $O(dt)$）。
3. **刚性大 $\lambda$ 实测偏差（如 `narrow_passage`/`antipodal_swap` 中 $\lambda = 80, dt = 0.04 \implies \lambda dt = 3.2$）**：

| $\lambda$ | $dt$ | $k=1$ $\eta_{\mathrm{code}}$ | $k=1$ $\eta_{\mathrm{exact}}$ | 稳态 $\eta_{\mathrm{code}} = \frac{\lambda dt}{1+\lambda dt}$ | 稳态 $\eta_{\mathrm{exact}} = 1-e^{-\lambda dt}$ | 稳态差 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.04 | 0.50000 | 0.50000 | — | — | 0.00000 |
| 1.0 | 0.04 | 0.50498 | 0.51000 | 0.03846 | 0.03921 | +0.00075 |
| 10.0 | 0.04 | 0.54819 | 0.59869 | 0.28571 | 0.32968 | +0.04397 |
| 80.0 | 0.04 | 0.76937 | 0.96083 | 0.76190 | 0.95924 | +0.19733 |

即当 $\lambda = 80$ 时，代码实际等价于比连续时间略长的遗忘时间窗口（但不破坏正性与质量守恒）。此外存在两处微小工程差异：[hg/field.py:372](../hg/field.py#L372) 在 $k=0$ 用 `lam > 1e4` 而在第 380 行对 $k \ge 1$ 用 `lam >= 1e4`；在 $\lambda \ge 10^4$ 时代码截断 $Z = 0, \eta = 1$（真实值 $Z \le 10^{-4}$）。

**状态更新（2026-12-22 已修复）**：上述 `hg/field.py` 的 `eta_k` ZOH 失配及 `k=0` / `k>=1` 的 `lam >= 1e4` 阈值差异**已修复对齐**（现已改用 `w_new = (1 - e) / lam`, `eta = w_new / z_new`，单测 `lam ∈ {0, 1, 10, 80, 1e4}` 误差 `≤ 1.11e-16`、质量严格为 `1.000000000000`）；上表保留作修复前历史审计对照。此外在 Stage 7 的 1-hop Gossip 平均（[stage7_full_distributed.py:135-145](../legacy/stage7_full_distributed.py#L137-L147)）中，行随机矩阵平均仅保证每个局部 $\bar{\rho}_i$ 的质量仍为 $1$，**不保证**全局平均 $\frac{1}{N}\sum_i \bar{\rho}_i$ 等于集中式 $\bar{\rho}_{\mathrm{global}}$（度不均匀时权重并非双随机）。

---

## 命题 2：纯 Neumann 泊松势场与保耗散临界阻尼动力学

### 2.1 纯 Neumann 泊松方程适定性与分布误差能量

**假设 A2**：$\Omega_{\mathrm{free}} \subset \mathbb{R}^3$ 为**有界、连通的 Lipschitz 开区域**。目标分布 $\tilde{\phi}$ 与遗忘密度 $\bar{\rho}_{\lambda}$ 满足 $\tilde{\phi}, \bar{\rho}_{\lambda} \in L^2(\Omega_{\mathrm{free}})$（更弱地，差值 $f := \tilde{\phi} - \bar{\rho}_{\lambda} \in (H^1(\Omega_{\mathrm{free}}))'$），且均已归一化：$\int_{\Omega_{\mathrm{free}}} \tilde{\phi}\,dV = \int_{\Omega_{\mathrm{free}}} \bar{\rho}_{\lambda}\,dV = 1$。

考虑纯 Neumann 边值问题（[stage4_zero_heuristic.py:45-65](../legacy/stage4_zero_heuristic.py#L47-L67)）：

$$
-\Delta \psi = f \quad \text{in } \Omega_{\mathrm{free}}, \qquad \partial_n \psi = 0 \quad \text{on } \partial\Omega_{\mathrm{free}}, \qquad \int_{\Omega_{\mathrm{free}}} \psi\,dV = 0.
$$

**定理 2a（相容性、存在唯一性与能量恒等式 — 严格成立）**：在假设 A2 下：

1. **相容性**：$\int_{\Omega_{\mathrm{free}}} f\,dV = \int_{\Omega_{\mathrm{free}}} \tilde{\phi}\,dV - \int_{\Omega_{\mathrm{free}}} \bar{\rho}_{\lambda}\,dV = 1 - 1 = 0$。
2. **存在唯一性**：令零均值 Sobolev 空间 $H^1_\diamond(\Omega_{\mathrm{free}}) := \{u \in H^1(\Omega_{\mathrm{free}}) : \int_{\Omega_{\mathrm{free}}} u\,dV = 0\}$。存在唯一弱解 $\psi \in H^1_\diamond(\Omega_{\mathrm{free}})$ 满足
   $$
   \int_{\Omega_{\mathrm{free}}} \nabla\psi \cdot \nabla v\,dV = \int_{\Omega_{\mathrm{free}}} f v\,dV, \qquad \forall v \in H^1(\Omega_{\mathrm{free}}).
   $$
3. **精确能量恒等式**：
   $$
   E := \frac{1}{2}\int_{\Omega_{\mathrm{free}}} (\tilde{\phi} - \bar{\rho}_{\lambda})\,\psi\,dV = \frac{1}{2}\|\nabla\psi\|_{L^2(\Omega_{\mathrm{free}})}^2 = \frac{1}{2}\|f\|_{\dot{H}^{-1}_N(\Omega_{\mathrm{free}})}^2 \ge 0,
   $$
   且 $E = 0 \iff \nabla\psi = 0\text{ a.e.} \iff \psi = 0 \iff \tilde{\phi} = \bar{\rho}_{\lambda}$ 在 $(H^1)'$（当 $f \in L^2$ 时即 a.e.）中成立。

**证明**：

1. 相容性直接由命题 1 的质量守恒与 $\tilde{\phi}$ 归一化给出。
2. 因 $\Omega_{\mathrm{free}}$ 有界、连通且具 Lipschitz 边界，$H^1_\diamond(\Omega_{\mathrm{free}})$ 为 $H^1$ 的闭子空间，且 Poincaré–Wirtinger 不等式保证存在常数 $C_P > 0$ 使 $\|u\|_{L^2} \le C_P \|\nabla u\|_{L^2}$ 对所有 $u \in H^1_\diamond$ 成立。因此对称双线性型 $a(u, v) = \int_{\Omega_{\mathrm{free}}} \nabla u \cdot \nabla v\,dV$ 连续且在 $H^1_\diamond$ 上强制：$a(u, u) = \|\nabla u\|_{L^2}^2 \ge \frac{1}{1 + C_P^2}\|u\|_{H^1}^2$。由 Lax–Milgram 定理存在唯一 $\psi \in H^1_\diamond$ 使 $a(\psi, w) = \langle f, w \rangle$ 对所有 $w \in H^1_\diamond$ 成立。对任意 $v \in H^1$，记 $\bar{v} = \frac{1}{|\Omega_{\mathrm{free}}|}\int_{\Omega_{\mathrm{free}}} v\,dV$，则 $v - \bar{v} \in H^1_\diamond$，由 $\nabla\bar{v} = 0$ 及相容性 $\langle f, \bar{v}\rangle = \bar{v}\int f = 0$ 得 $a(\psi, v) = \langle f, v \rangle$。
3. 取测试函数 $v = \psi$ 即得 $\int f \psi\,dV = \|\nabla\psi\|_{L^2}^2$。同时对偶范数 $\|f\|_{\dot{H}^{-1}_N} = \sup_{v \in H^1_\diamond \setminus \{0\}} \frac{\langle f, v\rangle}{\|\nabla v\|_{L^2}} = \sup_{v \in H^1_\diamond \setminus \{0\}} \frac{\int \nabla\psi\cdot\nabla v}{\|\nabla v\|_{L^2}} = \|\nabla\psi\|_{L^2}$（Cauchy–Schwarz 在 $v = \psi$ 取等）。最后 $E = 0 \implies \|\nabla\psi\|_{L^2} = 0$，由 Poincaré–Wirtinger 得 $\psi = 0$，代入弱形式得 $\langle f, v\rangle = 0\;\forall v \in H^1$。$\blacksquare$

**离散实现核验与缺口**：
- [hg/field.py:174-210](../hg/field.py#L174-L210) 构建的 7 点 Neumann 拉普拉斯矩阵 $L$ 对称半正定；当且仅当自由体素图**单连通**时 $\ker(L) = \mathrm{span}(\mathbf{1})$。若存在被障碍隔开的孤立自由体素腔体，则需在每个连通分支上分别满足相容性。
- [stage4_zero_heuristic.py:52-62](../legacy/stage4_zero_heuristic.py#L54-L64) 先显式减去 `mean(b)` 消除浮点漂移，再以 CG（`rtol=1e-4, atol=1e-9, maxiter=250`）求解 $(L + \varepsilon I)x = b$（$\varepsilon = 10^{-8}$）并减去 `mean(x)`。需要诚实指出：注释中所谓“规范钉扎在梯度中抵消”**仅对常数零空间模态严格成立**；在非零特征值 $\mu_m > 0$ 的模态上，它实际引入了相对幅度为 $\varepsilon / \mu_m$ 的极微弱筛选（Screened）扰动，并使离散能量满足 $\frac{1}{2}(b^\top x)\Delta V = \frac{1}{2}x^\top(L + \varepsilon I)x\,\Delta V \ge 0$（忽略 CG 未完全收敛时的残差）。

### 2.2 零功率陀螺项的精确代码核验

实际代码（[stage4c_clean_physics.py:150-156](../legacy/stage4c_clean_physics.py#L152-L158)、[stage5_unified_socp.py:208-213](../legacy/stage5_unified_socp.py#L210-L215)）定义为：

$$
\hat{v} = \begin{cases} v / \|v\|_2, & \|v\|_2 > \epsilon_v, \\ 0, & \|v\|_2 \le \epsilon_v, \end{cases} \qquad f_{\mathrm{gyro}}(p, v, t) = \omega_0 \big(v_{\mathrm{flux}} - (v_{\mathrm{flux}}\cdot\hat{v})\hat{v}\big)\min(\|v\|_2, 1),
$$

其中阈值 $\epsilon_v = 10^{-4}$。

**引理 2b（陀螺功率 — 严格分段结果）**：
1. 当 $\|v\|_2 > 10^{-4}$ 或 $v = 0$ 时，$f_{\mathrm{gyro}} \cdot v \equiv 0$ 严格成立：若 $\|v\|_2 > 10^{-4}$，则
   $$
   \big(v_{\mathrm{flux}} - (v_{\mathrm{flux}}\cdot\hat{v})\hat{v}\big)\cdot v = v_{\mathrm{flux}}\cdot v - (v_{\mathrm{flux}}\cdot v)\|\hat{v}\|_2^2 = 0.
   $$
2. **代码边界例外**：当 $0 < \|v\|_2 \le 10^{-4}$ 时，由于代码中 $\hat{v} = 0$，实际有 $f_{\mathrm{gyro}} = \omega_0 v_{\mathrm{flux}} \|v\|_2$，从而
   $$
   f_{\mathrm{gyro}} \cdot v = \omega_0 (v_{\mathrm{flux}}\cdot v)\|v\|_2 \neq 0 \quad (\text{一般非零}),
   $$
   但功率绝对值被严格界定在 $|f_{\mathrm{gyro}} \cdot v| \le \omega_0 \|v_{\mathrm{flux}}\|_2 \|v\|_2^2 \le 10^{-8} \omega_0 \|v_{\mathrm{flux}}\|_2$。

### 2.3 饱和驱动力的非保守性、耗散/Lyapunov 边界与端速度定理

标称加速度（[stage4c_clean_physics.py:147-158](../legacy/stage4c_clean_physics.py#L149-L160)）为：

$$
s(p, t) := \begin{cases} \min\!\left(1, \dfrac{a_{\max}}{F_{\mathrm{scale}}\|\nabla\psi(p, t)\|_2}\right), & \nabla\psi(p, t) \neq 0, \\ 1, & \nabla\psi(p, t) = 0, \end{cases} \qquad s(p, t) \in (0, 1], \qquad f_{\mathrm{sat}} = s(p, t)\,F_{\mathrm{scale}}\nabla\psi(p, t),
$$

（上述约定对应代码中 `np.where(f_nrm > a_max_g, ...)`。）

$$
\dot{p} = v, \qquad \dot{v} = f_{\mathrm{sat}} + f_{\mathrm{gyro}} - 2\omega_0 v.
$$

**核心诚实区分（向量范数饱和 vs 标量势饱和）**：

> **关键警告**：$f_{\mathrm{sat}}$ 仅保证与 $\nabla\psi$ **同向对齐**（$f_{\mathrm{sat}}\cdot\nabla\psi = s\,F_{\mathrm{scale}}\|\nabla\psi\|_2^2 > 0$ 当 $\nabla\psi \neq 0$），在饱和区（$s < 1$）一般**不是任何标量势函数的精确梯度**！

计算其旋度（冻结 $\psi \in C^2$ 且在 $s < 1$ 的开集内）：

$$
\nabla \times f_{\mathrm{sat}} = F_{\mathrm{scale}}\,\nabla s \times \nabla\psi = -\frac{a_{\max}}{\|\nabla\psi\|_2^2}\,\nabla(\|\nabla\psi\|_2) \times \nabla\psi,
$$

只要 $\nabla(\|\nabla\psi\|_2)$ 与 $\nabla\psi$ 不平行，即有 $\nabla \times f_{\mathrm{sat}} \neq 0$。若尝试对冻结 $\psi$ 取机械能 $H(p, v) := \frac{1}{2}\|v\|_2^2 - F_{\mathrm{scale}}\psi(p)$（忽略 $\|v\|\le 10^{-4}$ 分支），则

$$
\dot{H} = v\cdot(f_{\mathrm{sat}} - F_{\mathrm{scale}}\nabla\psi) + v\cdot f_{\mathrm{gyro}} - 2\omega_0\|v\|_2^2 = -\big(1 - s(p)\big)F_{\mathrm{scale}}(v\cdot\nabla\psi) - 2\omega_0\|v\|_2^2.
$$

当 $s(p) < 1$ 且 $v\cdot\nabla\psi < 0$（智能体在强梯度区逆势减速）时，首项为**正**，故 $\dot{H}$ **不定号**！不能在饱和区直接宣称 $\dot{H} \le -2\omega_0\|v\|_2^2$。

**定理 2c（标称动力学的端速度界、单轴刹停距离与条件化耗散）**：

1. **端速度与制动距离上界（严格成立，无需 $\psi$ 冻结，也不依赖 $f_{\mathrm{sat}}$ 保守性）**：假设在无安全滤波干预下执行上述标称动力学，且 $\|f_{\mathrm{sat}}\|_2 \le a_{\max}$，$f_{\mathrm{gyro}}\cdot v = 0$（对 $\|v\| > 10^{-4}$ 严格成立）。则对任何满足 $\|v(t)\| > 10^{-4}$ 的时间区间，
   $$
   \frac{d}{dt}\|v\|_2 = \hat{v}\cdot f_{\mathrm{sat}} - 2\omega_0\|v\|_2 \le a_{\max} - 2\omega_0\|v\|_2.
   $$
   由比较引理（Grönwall 不等式），令 $v_{\mathrm{term}} := \frac{a_{\max}}{2\omega_0} = \frac{1}{2}\sqrt{a_{\max} L_{\mathrm{dom}}}$，有
   $$
   \|v(t)\|_2 \le e^{-2\omega_0(t - t_0)}\|v(t_0)\|_2 + v_{\mathrm{term}}\big(1 - e^{-2\omega_0(t - t_0)}\big).
   $$
   特别地，在 $v_{\mathrm{term}} > 10^{-4}$ 时，球 $\{v : \|v\|_2 \le v_{\mathrm{term}}\}$ 对标称动力学正向不变（即便初值位于 $\|v(t_0)\|_2 \le 10^{-4}$，任何试图突破 $v_{\mathrm{term}}$ 的连续轨迹必先穿越区间 $(10^{-4}, v_{\mathrm{term}}]$，而在外边界 $\|v\|_2 = v_{\mathrm{term}}$ 上有 $\frac{d}{dt}\|v\|_2 \le a_{\max} - 2\omega_0 v_{\mathrm{term}} = 0$），从 $v_{\mathrm{term}}$ 以最大减速度 $a_{\max}$ 直线刹停的距离为
   $$
   s_{\mathrm{term}} = \frac{v_{\mathrm{term}}^2}{2 a_{\max}} = \frac{\frac{1}{4}a_{\max} L_{\mathrm{dom}}}{2 a_{\max}} = \frac{L_{\mathrm{dom}}}{8}.
   $$
   *(对比实测：无障场景 `grand_choreography` 为 $12\times 12\times 6.4$ 空盒，$L_{\mathrm{dom}} = 9.732\text{ m}$，$a_{\max}=5.0$ 时 $v_{\mathrm{term}}=3.49\text{ m/s}$、实测 `v_max=3.23 m/s`；带障场景在 `(24,24,12)` 上按实际 `Grid3D` 自由体积计算——`narrow_passage` 的 $L_{\mathrm{free}}=9.485\text{ m}$ 对应 $v_{\mathrm{term}}=3.267\text{ m/s}$（实测 `3.16 m/s`），`maze_3d` 的 $L_{\mathrm{free}}=9.433\text{ m}$ 对应 $v_{\mathrm{term}}=3.258\text{ m/s}$（实测 `3.17 m/s`）。)*

2. **冻结势场下的严格耗散与 LaSalle 原理（仅限未饱和区或标量势替换）**：若 $\psi(p)$ 与时间无关且属于 $C^1(\Omega_{\mathrm{free}})$，并且系统轨迹始终位于**未饱和区** $\{p : F_{\mathrm{scale}}\|\nabla\psi(p)\|_2 \le a_{\max}\}$（或将 $f_{\mathrm{sat}}$ 替换为某个满足 $f = \nabla U(\psi)$、$U'(\psi) > 0$ 的标量势梯度力，此时取 $H_U = \frac{1}{2}\|v\|_2^2 - U(\psi)$；注意仅靠 $U(\psi)$ 一般无法保证全局 pointwise $\|\nabla U(\psi)\|_2 \le a_{\max}$），忽略 $\epsilon_v = 10^{-4}$ 截断，则
   $$
   \dot{H}(p, v) = -2\omega_0\|v\|_2^2 \le 0.
   $$
   若进一步假设轨迹留在某**紧正向不变集** $K \subset \Omega_{\mathrm{free}} \times \mathbb{R}^3$ 内（且无安全滤波器干扰），由 LaSalle 不变集原理，轨迹收敛于 $\{v \equiv 0\}$ 内的最大不变子集，即平衡点集 $\{(p, 0) : \nabla\psi(p) = 0\}$。

3. **平衡点无虚假滞留（对 $f_{\mathrm{sat}}$ 仍成立）**：在开集 $\Omega_{\mathrm{free}}$ 内部（无安全滤波介入、$v_{\mathrm{flux}}$ 有限），平衡点满足 $v = 0$（故 $f_{\mathrm{gyro}} = 0$）且 $f_{\mathrm{sat}}(p) = 0 \iff \nabla\psi(p) = 0$，因此饱和操作本身**不引入**新的内部平衡点。

**证明**：第 1 条由 $\frac{d}{dt}(\frac{1}{2}\|v\|^2) = v\cdot f_{\mathrm{sat}} + v\cdot f_{\mathrm{gyro}} - 2\omega_0\|v\|^2 \le \|v\|(a_{\max} - 2\omega_0\|v\|)$ 两边除以 $\|v\| > 0$ 并乘积分因子 $e^{2\omega_0 t}$ 积分即得；第 2 条由 $\dot{H} = v\cdot \dot{v} - F_{\mathrm{scale}}\nabla\psi\cdot v = -2\omega_0\|v\|^2 \le 0$ 及 LaSalle 定理得出（$v \equiv 0 \implies \dot{v} = F_{\mathrm{scale}}\nabla\psi(p) = 0$）；第 3 条由 $s(p) > 0$ 直接得出。$\blacksquare$

### 2.4 未证缺口与边界

1. **饱和区的全局渐近收敛未证**：因 $s < 1$ 时 $\nabla \times f_{\mathrm{sat}} \neq 0$，在理论上无法排除强非保守旋度与阻尼不足耦合产生极限环；实际未观察到发散，但缺乏全局 Lyapunov 函数。
2. **LaSalle 边界与鞍点/局部极小**：(a) 收敛集 $\{\nabla\psi = 0\}$ 包含鞍点与局部极小，而非仅全局极大；(b) $\partial_n\psi = 0$ 仅消除法向驱动力，不能单独保证二阶惯性体不撞壁（需依赖安全滤波器），而安全滤波器介入时又会在边界产生新的投影平衡点（$a_{\mathrm{nom}}$ 垂直指向边界）；(c) 安全滤波器可将 $a_i$ 推向 $v_i$ 方向以避碰/避障，此时定理 2c 第 1 条的上界可能被局部突破。
3. **时变 $\bar{\rho}_{\lambda}$ 与闭环分布能量 $E$ 的非单调性**：对固定 $\tilde{\phi}$ 求导得 $\dot{E} = -\langle \partial_t\bar{\rho}_\lambda, \psi\rangle = -\frac{1}{Z}\langle \rho - \bar{\rho}_\lambda, \psi\rangle$。仅在**瞬时极限** $\lambda \to \infty$（$\bar{\rho} = \rho$）、忽略 `deposit_agents` 边界归一化因子 $s_i(p_i)$ 梯度与高斯平滑核差异（代码直接采样 $\nabla\psi(p_i)$ 而非 $\int K_\sigma(q-p_i)\nabla\psi(q)\,dq$）、且未饱和、$f_{\mathrm{gyro}}=0$ 时，有近似
   $$
   \frac{d}{dt}\left(\frac{1}{2}\sum_{i=1}^N \|v_i\|_2^2 + N F_{\mathrm{scale}} E\right) \approx -2\omega_0\sum_{i=1}^N \|v_i\|_2^2 \le 0.
   $$
   对于有限 $\lambda(t)$（包括搜索 $\lambda = 0$）或时变 $\tilde{\phi}(t)$，$E(t)$ **不保证单调递减**（与实测一致，如 `grand_choreography` 与 `antipodal_swap` 均存在 `E_min < E_final`）。

### 2.5 C++20 定稿标称律 `N_sqrtConc_sat`：量纲恒等式、稀释消除与耗散边界

对照 [cpp/include/hg/runner.hpp](../cpp/include/hg/runner.hpp)（`compute_nom_vec`），最新纯 C++20 标称律将第 2.3 节扩展为：

$$
f_{\mathrm{pois}, i} = n_{\mathrm{eff}, i}\,F_{\mathrm{scale}}\,\nabla\psi_g(p_i), \qquad s_i = \min\!\left(1,\; \frac{a_{\max, i}}{\|f_{\mathrm{pois}, i}\|_2}\right), \qquad f_{\mathrm{drv}, i} = s_i f_{\mathrm{pois}, i},
$$

$$
c_{\mathrm{loc}, i} = 2\omega_0 \sqrt{\max\!\big(1,\; s_i V_{\mathrm{free}}\,\tilde{\phi}_g(p_i)\big)}, \qquad a_{\mathrm{nom}, i} = f_{\mathrm{drv}, i} + f_{\mathrm{gyro}, i} - c_{\mathrm{loc}, i}\,v_i,
$$

其中集中式取组规模 $n_{\mathrm{eff}, i} = N_g$，分布式 Gossip 取 1-hop 同组邻机数 $|N_i|$（单机任务取 $1$），无任何人工经验常数。

**命题 2d（`N_sqrtConc_sat` 的精确代数性质与边界）**：

1. **端速度与制动距离界加强（严格成立）**：因 $c_{\mathrm{loc}, i} \ge 2\omega_0$ 处处成立且 $\|f_{\mathrm{drv}, i}\|_2 \le a_{\max, i}$，对 $\|v_i\|_2 > 10^{-4}$ 有
   $$
   \frac{d}{dt}\|v_i\|_2 = \hat{v}_i\cdot f_{\mathrm{drv}, i} - c_{\mathrm{loc}, i}\|v_i\|_2 \le a_{\max, i} - 2\omega_0\|v_i\|_2,
   $$
   故定理 2c 第 1 条的端速度球 $\|v_i\|_2 \le v_{\mathrm{term}} = \frac{1}{2}\sqrt{a_{\max, i} L_{\mathrm{dom}}}$ 与单轴刹停距离 $s_{\mathrm{term}} = L_{\mathrm{dom}}/8$ 依然严格成立。
2. **质量稀释抵消（结构标度）**：组内 $N_g$ 架机各以权重 $1/N_g$ 注入 $\rho_g = \frac{1}{N_g}\sum_j K_\sigma(\cdot - p_j)$；单个智能体位移对右端项 $\tilde{\phi}_g - \bar{\rho}_g$ 的一阶扰动幅度按 $O(1/N_g)$ 缩放。乘以 $n_{\mathrm{eff}} = N_g$ 恰好抵消该 $1/N_g$ 稀释（避免 `narrow_passage`、`maze_3d` 与双环中的个体掉队）。
3. **均匀目标精确退化（严格成立）**：当 $\tilde{\phi}_g \equiv 1/V_{\mathrm{free}}$（各态历经均匀覆盖）时，$s_i V_{\mathrm{free}}\tilde{\phi}_g(p_i) = s_i \le 1$，故 $c_{\mathrm{loc}, i} \equiv 2\omega_0$ 严格退化回基准临界阻尼。
4. **集中目标的泊松迹刚度量纲恒等式（条件化标度，零魔数）**：由 $-\Delta\psi_g = \tilde{\phi}_g - \bar{\rho}_g$、$F_{\mathrm{scale}} = a_{\max} L_{\mathrm{dom}}^2$、$V_{\mathrm{free}} = L_{\mathrm{dom}}^3$ 与 $\omega_0^2 = a_{\max}/L_{\mathrm{dom}}$，饱和冻结后的局部位置恢复刚度矩阵 $K_p := s_i F_{\mathrm{scale}}\,\nabla^2\psi_g$ 的迹满足精确恒等式
   $$
   \mathrm{tr}(K_p) = s_i F_{\mathrm{scale}}(-\Delta\psi_g) = s_i \left(\frac{a_{\max}}{L_{\mathrm{dom}}}\right) L_{\mathrm{dom}}^3 (\tilde{\phi}_g - \bar{\rho}_g) = s_i \omega_0^2 V_{\mathrm{free}}(\tilde{\phi}_g - \bar{\rho}_g).
   $$
   忽略非负项 $\bar{\rho}_g$ 并取迹刚度与基准 $\omega_0^2$ 的上包络 $\omega_{\mathrm{loc}}^2 = \omega_0^2 \max(1, s_i V_{\mathrm{free}}\tilde{\phi}_g(p_i))$，即得临界阻尼 $c_{\mathrm{loc}} = 2\omega_{\mathrm{loc}}$，无需先验指定目标分布的余维数。
5. **诚实边界与未证缺口**：三维各向同性高斯峰的单轴刚度约为 $\frac{1}{3}\mathrm{tr}(K_p)$，圆环约为 $\frac{1}{2}\mathrm{tr}(K_p)$，平面约为 $\mathrm{tr}(K_p)$，取全迹在低余维峰上偏过阻尼（这解释了 `crossing_14` 径向超调由 `1.03 m` 压至 `0.010 m`，同时 `herding_3d` 在外围斥力对抗下捕获由 `9/10` 微降至 `7/10`）；此外，非线性区 $f_{\mathrm{drv}}$ 未计入 $n_{\mathrm{eff}}$ 对迹刚度的额外倍增（集中式峰顶 $N_g$ 架机共同分担同一峰），且 $s_i$ 空间变化仍使 $f_{\mathrm{drv}}$ 非保守。

---

## 命题 3：圆环内爆减速度上界（解释 Stage 5 vs Stage 5b）

### 3.1 几何设定

设 $N \ge 3$ 架无人机均匀分布于 $\mathbb{R}^3$ 中某平面（可经任意正交旋转 $Q \in SO(3)$ 倾斜，如 [hg/tasks.py:337](../hg/tasks.py#L337) 倾斜 $18^\circ$）上以 $c$ 为圆心、半径 $R > 0$ 的圆环顶点：

$$
\theta_i = \frac{2\pi i}{N}, \qquad u_i = Q\begin{pmatrix}\cos\theta_i \\ \sin\theta_i \\ 0\end{pmatrix}, \qquad p_i = c + R\,u_i, \qquad i = 0, \dots, N-1,
$$

下标按模 $N$ 计，安全间距为 $d_{\mathrm{safe}} > 0$，每机加速度受限 $\|a_i\|_2 \le a_{\max}$。

### 3.2 严格定理

**定理 3（最小物理半径、相邻弦集体减速度硬上界与最早刹车半径）**：

1. **最小可行半径**：
   $$
   \min_{i \neq j} \|p_i - p_j\|_2 \ge d_{\mathrm{safe}} \iff R \ge R_{\min} := \frac{d_{\mathrm{safe}}}{2\sin(\pi/N)}.
   $$
2. **任意 3D 加速度下的瞬时相邻弦闭合减速度硬上界**：设 $n_{i, i+1} := \frac{p_i - p_{i+1}}{\|p_i - p_{i+1}\|_2} = \frac{u_i - u_{i+1}}{2\sin(\pi/N)}$ 为相邻两机的单位法向。对**任意**满足 $\|a_i\|_2 \le a_{\max}$ 的三维加速度向量 $\{a_i\}_{i=0}^{N-1}$（不要求径向对称或共面），必有
   $$
   \min_{0 \le i \le N-1} n_{i, i+1}^\top (a_i - a_{i+1}) \le \frac{1}{N}\sum_{i=0}^{N-1} n_{i, i+1}^\top (a_i - a_{i+1}) \le 2 a_{\max} \sin\!\left(\frac{\pi}{N}\right).
   $$
   若为均匀径向运动 $a_i = \ddot{R}\,u_i$（$|\ddot{R}| \le a_{\max}$），则每对相邻弦的法向减速度恰为 $n_{i,i+1}^\top(a_i - a_{i+1}) = 2\ddot{R}\sin(\pi/N) \le 2a_{\max}\sin(\pi/N)$（取等号于 $\ddot{R} = a_{\max}$）。若额外施加切向环流加速度 $a_\theta$，则可用径向制动减至 $\sqrt{a_{\max}^2 - a_\theta^2} \le a_{\max}$。
3. **与成对假设 $2a_{\max}$ 的严格阈值对比**：
   - 因对**全部 $N \ge 3$** 都有 $0 < \pi/N \le \pi/3$，故 $\sin(\pi/N) \le \frac{\sqrt{3}}{2} < 1$，因此
     $$
     2 a_{\max} \sin\!\left(\frac{\pi}{N}\right) < 2 a_{\max} \quad \text{对所有 } N \ge 3 \text{ 严格成立!}
     $$
   - 进一步，在 $N = 6$ 时 $2\sin(\pi/6) = 1$（恰好等于单机上限 $a_{\max}$）；对**全部 $N \ge 7$** 有 $2\sin(\pi/N) < 1$，故
     $$
     2 a_{\max} \sin\!\left(\frac{\pi}{N}\right) < a_{\max} \quad \text{对所有 } N \ge 7 \text{ 严格成立}
     $$
     （即环向集体闭合减速度甚至严格小于**单架**无人机的最大加速度）。
4. **最早物理刹车半径 vs 朴素成对刹车半径**：设圆环以径向内收速度 $v_{\mathrm{rad}} = -\dot{R} > 0$ 收缩（$v_i = -v_{\mathrm{rad}} u_i$），则维持 $R(t) \ge R_{\min}$ 至停住的最早刹车半径为
   $$
   R_{\mathrm{brake}}^{\mathrm{ring}} = R_{\min} + \frac{v_{\mathrm{rad}}^2}{2 a_{\max}}.
   $$
   而朴素成对制动条件 $h = d - d_{\mathrm{safe}} \ge v_c^2 / (2 a_{\mathrm{eff}})$ 取 $a_{\mathrm{eff}} = 2 a_{\max}$、$v_c = 2 v_{\mathrm{rad}}\sin(\pi/N)$、$h = 2(R - R_{\min})\sin(\pi/N)$ 时，给出的触发半径仅为
   $$
   R_{\mathrm{brake}}^{\mathrm{pair}} = R_{\min} + \frac{v_{\mathrm{rad}}^2 \sin(\pi/N)}{2 a_{\max}} < R_{\mathrm{brake}}^{\mathrm{ring}},
   $$
   相当于虚构了物理上不可能达到的径向减速度 $a_{\mathrm{rad}}^{\mathrm{implied}} = a_{\max} / \sin(\pi/N)$。

**证明**：

1. 因 $Q \in SO(3)$ 保距，任意两机间距离为 $\|p_i - p_{i+k}\|_2 = R\sqrt{(\cos\theta_i - \cos\theta_{i+k})^2 + (\sin\theta_i - \sin\theta_{i+k})^2} = 2R\sin\!\left(\frac{k\pi}{N}\right)$（$1 \le k \le N-1$）。由于 $\sin(x)$ 在 $(0, \pi/2]$ 递增且关于 $\pi/2$ 对称，最小值在 $k = 1$（或 $N-1$）处取得，即 $\min_{i\neq j} \|p_i - p_j\|_2 = 2R\sin(\pi/N)$。
2. 对循环求和重新按节点 $k$ 编排下标（利用 $n_{k-1, k} = -n_{k, k-1}$）：
   $$
   \sum_{i=0}^{N-1} n_{i, i+1}^\top (a_i - a_{i+1}) = \sum_{k=0}^{N-1} (n_{k, k+1} + n_{k, k-1})^\top a_k.
   $$
   由三角恒等式 $u_{k+1} + u_{k-1} = 2\cos(2\pi/N)\,u_k$ 及 $1 - \cos(2\pi/N) = 2\sin^2(\pi/N)$：
   $$
   n_{k, k+1} + n_{k, k-1} = \frac{2u_k - (u_{k+1} + u_{k-1})}{2\sin(\pi/N)} = \frac{4\sin^2(\pi/N)\,u_k}{2\sin(\pi/N)} = 2\sin\!\left(\frac{\pi}{N}\right) u_k.
   $$
   由 Cauchy–Schwarz 与 $\|u_k\|_2 = 1$、$\|a_k\|_2 \le a_{\max}$：
   $$
   \min_i n_{i, i+1}^\top (a_i - a_{i+1}) \le \frac{1}{N}\sum_{k=0}^{N-1} 2\sin\!\left(\frac{\pi}{N}\right) u_k^\top a_k \le 2 a_{\max} \sin\!\left(\frac{\pi}{N}\right).
   $$
   均匀径向情形直接将 $a_i = \ddot{R} u_i$ 代入 $n_{i, i+1}^\top(u_i - u_{i+1}) = \frac{\|u_i - u_{i+1}\|_2^2}{2\sin(\pi/N)} = 2\sin(\pi/N)$ 即可。切向分量 $t_i = Q(-\sin\theta_i, \cos\theta_i, 0)^\top$ 满足 $n_{i, i+1}^\top(t_i - t_{i+1}) = 0$，不贡献法向加速度，同时挤占 $\|a_i\|_2 \le a_{\max}$ 预算。**注**：若存在非零切向*速度* $v_\theta \neq 0$，弦距二阶导 $\ddot{d}_{i,i+1} = n_{i,i+1}^\top(a_i - a_{i+1}) + \|v_{i,i+1,\perp}\|_2^2 / d_{i,i+1}$ 会多出非负离心项；定理 3(2) 严格界定的是法向加速度投影 $n_{i,i+1}^\top(a_i - a_{i+1})$ 而非含离心项的 $\ddot{d}_{i,i+1}$。
3. 阈值结论由 $\sin(\pi/N)$ 在 $N \ge 3$ 单调递减及 $\sin(\pi/3) = \sqrt{3}/2 < 1$、$\sin(\pi/6) = 1/2$ 直接得出。
4. 在 $\ddot{R} \le a_{\max}$ 下，由 $\frac{d}{dt}(\dot{R}^2) = 2\dot{R}\ddot{R} \ge 2 a_{\max}\dot{R}$（因内收时 $\dot{R} < 0$）积分至 $\dot{R} = 0$ 得最小停住半径 $R_{\mathrm{end}} \ge R - \frac{v_{\mathrm{rad}}^2}{2a_{\max}}$，要求 $R_{\mathrm{end}} \ge R_{\min}$ 即得 $R \ge R_{\mathrm{brake}}^{\mathrm{ring}}$。朴素成对条件化简：
   $$
   2(R - R_{\min})\sin(\pi/N) \ge \frac{\big(2 v_{\mathrm{rad}}\sin(\pi/N)\big)^2}{2(2 a_{\max})} = \frac{v_{\mathrm{rad}}^2\sin^2(\pi/N)}{a_{\max}} \iff R \ge R_{\min} + \frac{v_{\mathrm{rad}}^2\sin(\pi/N)}{2 a_{\max}}. \quad \blacksquare
   $$

### 3.3 `N = 12` 精确数值核验与对笔记表述的更正

代入 $N = 12,\; d_{\mathrm{safe}} = 0.72\text{ m},\; a_{\max} = 4.5\text{ m/s}^2,\; v_{\mathrm{rad}} = 2.66\text{ m/s}$：

| 量 | 解析式 | 精确值 |
|---|---|---:|
| $\sin(\pi/12)$ | $(\sqrt{6}-\sqrt{2})/4$ | `0.258819` |
| $2\sin(\pi/12)$ | $(\sqrt{6}-\sqrt{2})/2$ | `0.517638` |
| $R_{\min}$ | $0.72 / (2\sin(\pi/12))$ | `1.3909 m` |
| $2a_{\max}\sin(\pi/12)$ | 环向最大弦闭合减速度 | `2.3294 m/s²` (`0.5176 a_max`) |
| 相对成对假设 $2a_{\max} = 9.0$ 的比值 | $\sin(\pi/12)$ | **`25.88%`**（$1/3.8637$） |
| 朴素成对隐含径向减速度 | $a_{\max}/\sin(\pi/12)$ | `17.3867 m/s²` (`3.8637 a_max`) |
| 最早物理刹车半径 $R_{\mathrm{brake}}^{\mathrm{ring}}$ | $R_{\min} + v_{\mathrm{rad}}^2/(2a_{\max})$ | **`2.1771 m`**（$\approx 2.18\text{ m}$） |
| 朴素成对刹车半径 $R_{\mathrm{brake}}^{\mathrm{pair}}$ | $R_{\min} + v_{\mathrm{rad}}^2\sin(\pi/12)/(2a_{\max})$ | **`1.5944 m`**（$\approx 1.59\text{ m}$） |
| 刹车滞后量 | $R_{\mathrm{brake}}^{\mathrm{ring}} - R_{\mathrm{brake}}^{\mathrm{pair}}$ | `0.5827 m` |

- 当 `Stage 5` 延迟至 `t = 1.28 s`、`mean_R = 1.62 m` 时（[theory-note.md:120](./theory-note.md#L120)），若保持共面圆环内收，所需径向减速度为 $2.66^2 / (2(1.62 - 1.3909)) = 15.44\text{ m/s}^2 > 4.5\text{ m/s}^2$，物理上已不可逆；若拖至 `R = 1.59 m`，则需 $17.77\text{ m/s}^2$。与 [stage5b_stop_curve_swap.py:7](../legacy/stage5b_stop_curve_swap.py#L7) 注释 `R_brake = 2.18 m -> hit R = 1.59 m` 完全吻合。
- **事实核验小更正**：[theory-note.md:120](./theory-note.md#L120) 称“不到成对公式假设 $2a_{\max}$ 的四分之一”，精确比值为 $\sin(\pi/12) = 0.2588 > 0.25$，应表述为“**约为四分之一（25.9%）**”。
- **边界说明**：定理 3 的下界约束的是**瞬时平面正多边形**上的弦减速度；在三维空间中，随时间发生的**破对称错层**（旋转法向 $n_{i,i+1}$ 脱离原环平面）可绕开该平面限制——这正是 Stage 5b `coupled` 借助联合刹停曲线前瞻在 `antipodal_swap_curl` 与 `crossing_14_a3.2` 中自动错层穿越至 `min_mean_R < R_min` 的物理原因。

---

## 命题 4：闭式解析刹停曲线的正向不变性、递归可行性与全部边界缺口

### 4.1 定义

对每个智能体 $i$（加速度上限 $a_{\max, i} > 0$），定义刹停时间、截断时间与闭式直线全刹停曲线（[stage5b_stop_curve_swap.py:11-12, 60-63](../legacy/stage5b_stop_curve_swap.py#L11-L12)）：

$$
t_i(v_i) := \frac{\|v_i\|_2}{a_{\max, i}}, \qquad \tau_i(t, v_i) := \min\!\big(t, t_i(v_i)\big),
$$

$$
p_i^{\mathrm{brk}}(t; p_i, v_i) := \begin{cases}
p_i + \tau_i v_i - \dfrac{1}{2}\tau_i^2 a_{\max, i} \hat{v}_i, & v_i \neq 0, \\[6pt]
p_i, & v_i = 0,
\end{cases}
\qquad \hat{v}_i = \frac{v_i}{\|v_i\|_2}, \quad t \ge 0.
$$

（注：当 $t \ge t_i(v_i)$ 时，$p_i^{\mathrm{brk}}(t; p_i, v_i) \equiv p_i + \frac{\|v_i\|_2}{2 a_{\max, i}} v_i$；该式在 $v_i \to 0$ 时连续趋于 $p_i$。）

### 4.2 定理 4a：$C^1$（实为 $C^{1,1}$）连续性、特征值谱与无奇异有界雅可比

**定理 4a（正则性与雅可比谱 — 严格成立）**：映射 $(t, p, v) \mapsto p^{\mathrm{brk}}(t; p, v)$ 在 $[0, \infty) \times \mathbb{R}^3 \times \mathbb{R}^3$ 上属于**联合 $C^1$ 类**（且对固定 $t$ 具有局部 Lipschitz 连续梯度，即 $C^{1,1}$，但**不是 $C^2$**）。具体地，$\partial_p p^{\mathrm{brk}} = I_3$，且速度雅可比 $J_v(t, v) := \frac{\partial p^{\mathrm{brk}}(t; p, v)}{\partial v}$ 为对称正半定矩阵：

$$
J_v(t, v) = \begin{cases}
\left(t - \dfrac{a_{\max} t^2}{2\|v\|_2}\right) I_3 + \dfrac{a_{\max} t^2}{2\|v\|_2}\,\hat{v}\hat{v}^\top, & v \neq 0 \text{ 且 } 0 \le t < t_{\mathrm{stop}}(v), \\[8pt]
\dfrac{\|v\|_2}{2 a_{\max}}\big(I_3 + \hat{v}\hat{v}^\top\big), & v \neq 0 \text{ 且 } t \ge t_{\mathrm{stop}}(v), \\[8pt]
0, & v = 0.
\end{cases}
$$

其全部特征值与算子范数满足：
1. 若 $0 \le t < t_{\mathrm{stop}}(v)$：沿 $\hat{v}$ 的特征值为 $\mu_\parallel = t$（重数 1），正交于 $\hat{v}$ 的特征值为 $\mu_\perp = t\big(1 - \frac{t}{2 t_{\mathrm{stop}}}\big) \in (\frac{t}{2}, t]$（重数 2）；
2. 若 $t \ge t_{\mathrm{stop}}(v)$：$\mu_\parallel = \frac{\|v\|_2}{a_{\max}}$（重数 1），$\mu_\perp = \frac{\|v\|_2}{2 a_{\max}}$（重数 2）；
3. **跨切换面 $t = t_{\mathrm{stop}}(v)$ 连续**：两端极限均为 $\frac{\|v\|_2}{2 a_{\max}}(I_3 + \hat{v}\hat{v}^\top)$；
4. **跨 $v \to 0$ 连续与一致有界**：对一切 $(t, v) \in [0, \infty) \times \mathbb{R}^3$，
   $$
   0 \preceq J_v(t, v) \preceq \min\!\left(t, \frac{\|v\|_2}{a_{\max}}\right) I_3, \qquad \|J_v(t, v)\|_2 = \min\!\left(t, \frac{\|v\|_2}{a_{\max}}\right).
   $$
   故在任意有界速度球 $\|v\|_2 \le V_{\max}$ 上，$\|J_v(t, v)\|_2 \le V_{\max}/a_{\max}$ 对所有 $t \ge 0$ 一致有界；在任意有限时域 $t \in [0, T]$ 上，$\|J_v(t, v)\|_2 \le T$ 对所有 $v \in \mathbb{R}^3$ 一致有界；且当 $v \to 0$ 时 $J_v(t, v) \to 0$（对 $t \ge 0$ 一致）。

**证明**：

- 对 $v \neq 0, t < t_{\mathrm{stop}}$：利用 $D_v \|v\|_2 = \hat{v}^\top$ 及 $D_v \hat{v} = \frac{1}{\|v\|_2}(I_3 - \hat{v}\hat{v}^\top)$，
  $$
  J_v(t, v) = t I_3 - \frac{a_{\max} t^2}{2\|v\|_2}(I_3 - \hat{v}\hat{v}^\top) = \left(t - \frac{a_{\max} t^2}{2\|v\|_2}\right) I_3 + \frac{a_{\max} t^2}{2\|v\|_2}\hat{v}\hat{v}^\top.
  $$
  令 $P = \hat{v}\hat{v}^\top$，则 $P^2 = P$，$J_v \hat{v} = t\hat{v}$，$J_v w = (t - \frac{a_{\max}t^2}{2\|v\|_2})w$ 对一切 $w \perp \hat{v}$。因 $t/t_{\mathrm{stop}} \in [0, 1)$，有 $\frac{t}{2} < \mu_\perp \le t = \mu_\parallel < t_{\mathrm{stop}} = \frac{\|v\|_2}{a_{\max}}$。
- 对 $v \neq 0, t > t_{\mathrm{stop}}$：$p^{\mathrm{brk}} = p + \frac{\|v\|_2}{2 a_{\max}} v$，微分得
  $$
  J_v(t, v) = \frac{1}{2 a_{\max}}\big(\|v\|_2 I_3 + v \hat{v}^\top\big) = \frac{\|v\|_2}{2 a_{\max}}(I_3 + \hat{v}\hat{v}^\top),
  $$
  特征值为 $\mu_\parallel = \|v\|_2/a_{\max}$ 与 $\mu_\perp = \|v\|_2/(2a_{\max})$。
- 切换面 $t = t_{\mathrm{stop}}(v) = \|v\|_2 / a_{\max}$（$v \neq 0$）：左侧公式代入 $t = \|v\|_2 / a_{\max}$ 得 $\frac{a_{\max} t^2}{2\|v\|_2} = \frac{\|v\|_2}{2 a_{\max}}$，故 $t - \frac{a_{\max} t^2}{2\|v\|_2} = \frac{\|v\|_2}{2 a_{\max}}$，与右侧公式完全重合。同时 $\partial_t p^{\mathrm{brk}}(t, p, v) = (1 - \tau_i/t_{\mathrm{stop}})v$ 在 $t = t_{\mathrm{stop}}$ 两侧连续为 $0$。
- 原点 $v = 0$ 处：对任意固定 $t > 0$ 与满足 $0 < \|h\|_2 < a_{\max} t$ 的扰动 $h$，有 $t_{\mathrm{stop}}(h) < t$，故
  $$
  \|p^{\mathrm{brk}}(t; p, h) - p^{\mathrm{brk}}(t; p, 0)\|_2 = \left\|\frac{\|h\|_2}{2 a_{\max}} h\right\|_2 = \frac{\|h\|_2^2}{2 a_{\max}} = o(\|h\|_2),
  $$
  从而 Fréchet 导数 $J_v(t, 0) = 0$ 存在；而 $t = 0$ 时 $p^{\mathrm{brk}}(0; p, v) \equiv p$ 显然有 $J_v(0, 0) = 0$。由统一算子范数界 $\|J_v(t, v)\|_2 = \min(t, \|v\|_2/a_{\max}) \to 0$（当 $v \to 0$ 对一切 $t \ge 0$ 一致），知 $J_v$ 在 $[0,\infty)\times\mathbb{R}^3$ 上联合连续，且 $\partial_t p^{\mathrm{brk}}$ 在 $(t, v) \to (t_0, 0)$ 时趋于 $0$（因 $\|\partial_t p^{\mathrm{brk}}\|_2 \le \|v\|_2$）。故联合 $C^1$ 得证。
- **全局 Lipschitz（$C^{1,1}$）证明与非 $C^2$ 说明**：固定任意 $t \ge 0$，验证 $v \mapsto J_v(t, v)$ 在谱范数下全局 Lipschitz（常数恰为 $1/a_{\max}$，与 $t$ 无关）。对 $v \neq 0$，任取单位方向 $h = \alpha\hat{v} + \beta u$（$u \perp \hat{v},\;\alpha^2 + \beta^2 = 1$），在正交基 $(\hat{v}, u, w)$ 中计算方向导数：
  - 若 $\|v\|_2 < a_{\max} t$（即 $t > t_{\mathrm{stop}}$），$D_h\big(\|v\|_2 I_3 + v v^\top/\|v\|_2\big) = \mathrm{diag}\!\left(\begin{pmatrix}2\alpha & \beta\\ \beta & \alpha\end{pmatrix}, \alpha\right)$，其最大特征值绝对值为 $\frac{3|\alpha| + \sqrt{4 - 3\alpha^2}}{2} \le 2$（等价于 $12(|\alpha| - 1)^2 \ge 0$），故 $\|D_h J_v(t, v)\|_2 \le \frac{1}{a_{\max}}$（在 $|\alpha|=1$ 取等）；
  - 若 $\|v\|_2 > a_{\max} t$（即 $t < t_{\mathrm{stop}}$），写 $J_v(t, v) = t I_3 - \frac{a_{\max} t^2}{2} q(v)$（$q(v) = \frac{I_3 - \hat{v}\hat{v}^\top}{\|v\|_2}$），则 $D_h q(v) = \frac{1}{\|v\|_2^2}\mathrm{diag}\!\left(\begin{pmatrix}0 & -\beta\\ -\beta & -\alpha\end{pmatrix}, -\alpha\right)$，其最大特征值绝对值为 $\frac{|\alpha| + \sqrt{4 - 3\alpha^2}}{2\|v\|_2^2} \le \frac{2}{\sqrt{3}\|v\|_2^2}$（极大点 $|\alpha| = 1/\sqrt{3}$）；结合 $t < \|v\|_2/a_{\max}$ 得 $\|D_h J_v(t, v)\|_2 \le \frac{a_{\max}t^2}{2}\cdot\frac{2}{\sqrt{3}\|v\|_2^2} < \frac{1}{\sqrt{3}a_{\max}} < \frac{1}{a_{\max}}$。
  任意线段 $[v_1, v_2]$ 与球面 $\{\|v\|_2 = a_{\max} t\}$ 及原点 $\{0\}$ 至多交于有限个点（共至多 3 点），由 $J_v$ 在切换面与原点处的连续性及分段微积分基本定理即得 $\|J_v(t, v_1) - J_v(t, v_2)\|_2 \le \frac{1}{a_{\max}}\|v_1 - v_2\|_2$（故 $C^{1,1}$）。另一方面，跨 $t = t_{\mathrm{stop}}$ 时 $\partial_t^2 p^{\mathrm{brk}}$ 从 $-a_{\max}\hat{v}$ 跳至 $0$，且 $D_v \mu_\parallel$ 从 $0$ 跳至 $a_{\max}^{-1}\hat{v}^\top$；在 $t > 0, v = 0$ 处 $\|v\|_2(I + \hat{v}\hat{v}^\top)$ 不可微，故**不是 $C^2$**。$\blacksquare$

*(代码对照：[stage5b_stop_curve_swap.py:66-77](../legacy/stage5b_stop_curve_swap.py#L68-L79) 与上述公式逐项一致，且 $M(t) = \frac{1}{2}dt^2 I_3 + dt\,J_v(t, v)$ 是 $p^{\mathrm{brk}}(t; p + v\,dt + \frac{1}{2}a\,dt^2, v + a\,dt)$ 在 $a = 0$ 处的精确雅可比；在 $\|v\|_2 < 10^{-8}$ 时代码以 $J_v = 0$ 截断，误差仅为 $O(10^{-8}/a_{\max})$。)*

### 4.3 定理 4b：连续时间联合前向不变性、递归可行性与凸障支撑超平面性质

定义连续时间安全集合：

$$
\mathcal{S} := \Big\{(p, v) \in \mathbb{R}^{6N} :
\begin{array}{l}
\forall\,1 \le i < j \le N,\; \forall\,t \ge 0,\; \|p_i^{\mathrm{brk}}(t; p_i, v_i) - p_j^{\mathrm{brk}}(t; p_j, v_j)\|_2 \ge d_{\mathrm{safe}}, \\[2pt]
\forall\,1 \le i \le N,\; \forall\,o \in \mathcal{O},\; \forall\,t \ge 0,\; d_o\big(p_i^{\mathrm{brk}}(t; p_i, v_i)\big) \ge r_{\mathrm{safe}}
\end{array}\Big\},
$$

其中 $\mathcal{O}$ 为静态闭凸障碍物集合（包含有界盒壁面互补半空间；[hg/field.py:20-120](../hg/field.py#L20-L120) 中圆角长方体 `BoxObstacle` 为轴对齐盒与球的 Minkowski 和、带顶盖圆柱 `CylinderObstacle` 为柱与平板的交，二者均为闭凸集），$d_o(x)$ 为外正内负的有符号距离函数。

**定理 4b（半群时间平移、联合后备动作与前向不变性 — 严格成立）**：定义每机闭式后备动作

$$
a_i^*(v_i) := \begin{cases} -a_{\max, i}\,\hat{v}_i, & v_i \neq 0, \\ 0, & v_i = 0, \end{cases} \qquad i = 1, \dots, N.
$$

则：

1. **输入可行性**：$a^*(v) = (a_1^*(v_1), \dots, a_N^*(v_N)) \in \prod_{i=1}^N B(0, a_{\max, i})$ 对所有 $v \in \mathbb{R}^{3N}$ 成立。
2. **精确半群不变性**：从任意 $(p_i, v_i)$ 出发施加 $a_i^*$ 所得的唯一前向轨迹（在 $v_i = 0$ 处为有限时间停定解，且 $0 \in \overline{\mathrm{co}}\{-a_{\max,i}u : \|u\|=1\} = B(0, a_{\max,i})$）恰为 $(p_i(s), v_i(s)) = (p_i^{\mathrm{brk}}(s; p_i, v_i), \partial_s p_i^{\mathrm{brk}}(s; p_i, v_i))$，且满足精确时间平移关系：
   $$
   p_i^{\mathrm{brk}}\big(t;\, p_i(s), v_i(s)\big) = p_i^{\mathrm{brk}}(t + s;\, p_i, v_i), \qquad \forall\,s, t \ge 0.
   $$
3. **联合前向不变性与递归可行性**：若 $(p(0), v(0)) \in \mathcal{S}$，则沿上述全机联合后备策略，对**所有 $s \ge 0$** 均有 $(p(s), v(s)) \in \mathcal{S}$；特别取 $t = 0$ 知所有时刻满足 $\|p_i(s) - p_j(s)\|_2 \ge d_{\mathrm{safe}}$ 且 $d_o(p_i(s)) \ge r_{\mathrm{safe}}$。进一步，在任意允许控制下只要系统状态仍保持在 $\mathcal{S}$ 内，联合后备动作 $a^*(v)$ 始终是使系统留在 $\mathcal{S}$ 内的**可行解（递归可行）**。
4. **闭凸障碍的支撑超平面保守线性下界**：对任意闭凸集 $O \subset \mathbb{R}^3$ 及任意外部点 $x \notin O$（即 $d_O(x) > 0$），设 $q^* = \arg\min_{y \in O} \|x - y\|_2$ 为唯一欧氏投影点，$g = \nabla d_O(x) = \frac{x - q^*}{\|x - q^*\|_2}$ 为外法向，则对**一切** $x' \in \mathbb{R}^3$ 有全局下界：
   $$
   d_O(x') \ge d_O(x) + g^\top (x' - x).
   $$
   故对固定时刻 $t$，半空间约束 $d_O(x) + g^\top(x' - x) \ge r_{\mathrm{safe}}$ 是非凸外部约束 $d_O(x') \ge r_{\mathrm{safe}}$ 的**严格保守内近似**（对有界盒的仿射壁面则精确取等号）。

**证明**：

1. 显然 $\|a_i^*(v_i)\|_2 \in \{0, a_{\max,i}\} \le a_{\max,i}$。
2. 若 $v_i = 0$，则 $(p_i(s), v_i(s)) \equiv (p_i, 0)$，平移等式平凡成立。若 $v_i \neq 0$，在 $s \in [0, t_i)$ 内 $v_i(s) = v_i - a_{\max,i} s \hat{v}_i = (1 - s/t_i)v_i$ 方向保持不变（$\hat{v}_i(s) = \hat{v}_i$），且 $t_i(v_i(s)) = t_i - s$。令 $\tilde{\tau} = \min(t, t_i - s)$，则 $s + \tilde{\tau} = \min(t + s, t_i) = \tau_i(t + s, v_i)$，展开得：
   $$
   \begin{aligned}
   p_i^{\mathrm{brk}}(t; p_i(s), v_i(s))
   &= \Big(p_i + s v_i - \tfrac{1}{2}a_{\max,i} s^2 \hat{v}_i\Big) + \tilde{\tau}(v_i - a_{\max,i} s \hat{v}_i) - \tfrac{1}{2}a_{\max,i}\tilde{\tau}^2 \hat{v}_i \\
   &= p_i + (s + \tilde{\tau}) v_i - \tfrac{1}{2}a_{\max,i}(s + \tilde{\tau})^2 \hat{v}_i = p_i^{\mathrm{brk}}(t + s; p_i, v_i).
   \end{aligned}
   $$
   当 $s \ge t_i$ 时 $v_i(s) = 0$，$p_i(s) = p_i^{\mathrm{brk}}(t_i; p_i, v_i) = p_i^{\mathrm{brk}}(t + s; p_i, v_i)$，等式仍成立。
3. 若 $(p(0), v(0)) \in \mathcal{S}$，则对任意 $s \ge 0, t \ge 0$，由于 $t + s \ge 0$，
   $$
   \|p_i^{\mathrm{brk}}(t; p_i(s), v_i(s)) - p_j^{\mathrm{brk}}(t; p_j(s), v_j(s))\|_2 = \|p_i^{\mathrm{brk}}(t+s; p_i(0), v_i(0)) - p_j^{\mathrm{brk}}(t+s; p_j(0), v_j(0))\|_2 \ge d_{\mathrm{safe}},
   $$
   同理 $d_o(p_i^{\mathrm{brk}}(t; p_i(s), v_i(s))) = d_o(p_i^{\mathrm{brk}}(t+s; p_i(0), v_i(0))) \ge r_{\mathrm{safe}}$，故 $(p(s), v(s)) \in \mathcal{S}$。递归可行性即由 $a^*(v) \in \prod_i B(0, a_{\max,i})$ 且保持 $\mathcal{S}$ 不变给出。
4. 因 $O$ 闭凸且 $q^*$ 为 $x$ 在 $O$ 上的投影，投影变分不等式给出 $g^\top(y - q^*) \le 0$ 对一切 $y \in O$ 成立。由此，对任意 $x' \in \mathbb{R}^3$：
   - 若 $x' \notin O$，取 $y^* = \arg\min_{y \in O}\|x'-y\|_2$，则 $d_O(x') = \|x' - y^*\|_2 \ge g^\top(x' - y^*) = g^\top(x' - q^*) - g^\top(y^* - q^*) \ge g^\top(x' - q^*) = d_O(x) + g^\top(x' - x)$；
   - 若 $x' \in O$，因开半空间 $H^+ := \{w : g^\top(w - q^*) > 0\} \subset \mathbb{R}^3 \setminus O$，故 $x'$ 在支撑超平面 $\{w : g^\top(w - q^*) = 0\}$ 上的正交投影 $z = x' - g^\top(x' - q^*)g$ 必属于 $\overline{\mathbb{R}^3 \setminus O}$，从而 $\inf_{y \notin O}\|x' - y\|_2 \le \|x' - z\|_2 = -g^\top(x' - q^*)$，即 $d_O(x') = -\inf_{y \notin O}\|x' - y\|_2 \ge g^\top(x' - q^*) = d_O(x) + g^\top(x' - x)$ 依然成立。$\blacksquare$

*(注：在连续时间下若对任意 $t$ 满足 $\frac{d}{dt} d_o(p_i^{\mathrm{brk}}(t))$ 等约束，上述性质与 `stage5b` 的固定采样线性化共同作用。关于 `stage5b` 仅采样两个端点的缺陷见下节 (b)。)*

---

### 4.4 全部剩余缺口与工程边界（严格诚实声明）

定理 4b 证明的是**理想连续时间、全局通信、精确连续 $\min_{t \ge 0}$** 下的前向不变性。现行实现与理论之间存在以下 **5 个明确的未消除缺口**：

#### (a) $O(dt^2)$ 离散时间与 $a = 0$ 一阶线性化误差（定量解释 `antipodal_swap_nocurl` 的 `4 mm` 回落）

[stage5b_stop_curve_swap.py:52-77](../legacy/stage5b_stop_curve_swap.py#L54-L79) 将 $p_i^{\mathrm{brk}}(t; p_i + v_i dt + \frac{1}{2}a_i dt^2, v_i + a_i dt)$ 在 **$a_i = 0$** 处作一阶泰勒展开（而非在 $a_i = a_i^*$ 处展开）。代入真实后备动作 $a_i^* = -a_{\max, i}\hat{v}_i$（设 $\|v_i\|_2 > a_{\max, i} dt$）核验残差：

- 当 $t < t_i - dt$ 时：$\tau_i$ 未切换，一阶展开 $p_{\mathrm{lin}}(t, a_i^*)$ 与精确值 $p_i^{\mathrm{brk}}(t + dt; p_i, v_i)$ **精确相等（残差为 0）**；
- 当 $t \ge t_i$ 时：精确停止点为 $p_i + \frac{\|v_i\|_2^2}{2 a_{\max, i}}\hat{v}_i$，而一阶展开给出
  $$
  p_{\mathrm{lin}}(t, a_i^*) = p_i + \left(\|v_i\|_2 dt + \frac{\|v_i\|_2^2}{2 a_{\max, i}} - \frac{1}{2}a_{\max,i} dt^2 - \|v_i\|_2 dt\right)\hat{v}_i = p_{\mathrm{exact}} - \frac{1}{2}a_{\max, i} dt^2 \hat{v}_i.
  $$
  因此线性化**沿运动方向欠预测停止距离 $\frac{1}{2}a_{\max,i} dt^2$**（偏乐观！）：
  - 单机对墙/障碍：在 $a_{\max}=4.5, dt=0.04$ 时可达 $\frac{1}{2}\cdot 4.5 \cdot 0.04^2 = \mathbf{3.6\text{ mm}}$；
  - 双机对头：$n^\top(p_{\mathrm{lin},i} - p_{\mathrm{lin},j})$ 最多偏乐观 $\frac{1}{2}(a_{\max,i}+a_{\max,j})dt^2 = \mathbf{7.2\text{ mm}}$。
- 当 $a_i \perp v_i$（满额横向机动）且 $t \ge t_i$ 时，在高速渐近机制 $\|v_i\|_2 \gg a_{\max, i} dt$ 下，停止点曲率二阶项沿 $\hat{v}_i$ 产生约 $\frac{(a_{\max}dt)^2}{4a_{\max}} = \frac{1}{4}a_{\max}dt^2 = \mathbf{1.8\text{ mm}}$ 的欠预测主项（若速度很小，如 $\|v_i\|_2 = 0.05\text{ m/s}$、$a_{\max}=4.5, dt=0.04$，则横向位移二阶项占主导，总范数差可达 `2.84 mm`）。
- 当 $t_i - dt < t < t_i$ 时存在过渡残差（如 $v=2.0, t=0.42, t_i=0.444$ 时为 $-0.54\text{ mm}$）。

此外，成对距离的切向线性化 $\|x'\|_2 \ge n^\top x'$ 本身保守（无乐观误差），但上述 $O(dt^2)$ 停止点乐观偏差与极度对称下不可解的约束冲突叠加，定量吻合 [stage5b_stop_curve.json](../outputs/stage5/stage5b_stop_curve.json) 中 `antipodal_swap_nocurl | coupled` 出现的 `5/401` 步不可行与 `d_min = 0.716 / 0.72`（`4 mm` 回落）。若要消除该 $O(dt^2)$ 偏差，需改用多步迭代线性化（SQP/SCP）或在 $a_i = a_i^*$ 处展开并加入二阶余项裕度 $\frac{1}{2}a_{\max,i}dt^2$。

#### (b) 有限采样与障碍物仅查端点的严重漏检缺口

1. **机间 `n_samples = 13` 均匀采样**：令 $t_{\min} = \min(t_i, t_j), t_{\max} = \max(t_i, t_j)$。在 $[0, t_{\min}]$、$[t_{\min}, t_{\max}]$、$[t_{\max}, \infty)$ 三段上，$p_i^{\mathrm{brk}}(t) - p_j^{\mathrm{brk}}(t)$ 分别为二次、二次（一机静止）与常值多项式，故平方距离 $\|p_i^{\mathrm{brk}}(t) - p_j^{\mathrm{brk}}(t)\|_2^2$ 在前两段分别为**四次多项式**。仅在 13 个均匀采样点（间距 $\Delta t_s = t_{\max}/12$）上检查最小值并只取 `idx_min`（及近距时的 `0` 与 `-1`）不能严格排除采样间穿透或多峰局小。严格消除该缺口需对两段四次多项式求导并找全部三次导数实根（闭式 Cardano 解）。
2. **代码审计重要发现 — 静态障碍物仅采样两个端点**：[stage5b_stop_curve_swap.py:166](../legacy/stage5b_stop_curve_swap.py#L168)、[stage5c_all_coupled_stopcurve.py:107](../legacy/stage5c_all_coupled_stopcurve.py#L109) 与 [stage7_full_distributed.py:190](../legacy/stage7_full_distributed.py#L192) 对静态障碍均取 `ts = [0.0, t_i]`。注意：闭凸集的有符号距离函数 $d_O(x)$ 是**凸函数**而非凹函数（其下水平集 $O \oplus B_{r_{\mathrm{safe}}}$ 为凸集）！因此，一条直线刹停线段完全可能**两端都在障碍物外部（$d_O \ge r_{\mathrm{safe}}$），而中段斜穿柱子或圆角墙体**。仅对仿射壁面（`hs = sgn * (p - bval)` 是仿射函数）查两端点是严格充分的；对凸柱/盒障碍必须做线段-凸体精确最小距离（GJK/闭式投影）或至少加密采样。

#### (c) 有限通信半径 $R_{\mathrm{comm}}$ 零漏检的充分条件（区分两种界）

设每机速度满足 $\|v_i\|_2 \le V_{\max, i}$（在无安全滤波干预的标称动力学下由定理 2c 可取 $V_{\max, i} = v_{\mathrm{term}, i} = \frac{1}{2}\sqrt{a_{\max, i} L_{\mathrm{dom}}}$；若考虑安全滤波偏转或离散超调，须以全局实测/强制上界 $v_{\max}$ 替代）。

- **精确连续时间对头满刹停距离（两机即刻进入后备制动）**：每机最大刹停位移为 $\frac{V_{\max, i}^2}{2 a_{\max, i}}$，故任意对 $(i, j)$ 的刹停曲线发生碰撞的**必要条件**是初始距离满足
  $$
  \|p_i - p_j\|_2 \le R_{\mathrm{head\text{-}on}} := d_{\mathrm{safe}} + \frac{V_{\max, i}^2}{2 a_{\max, i}} + \frac{V_{\max, j}^2}{2 a_{\max, j}}.
  $$
  同质 $a_{\max}$ 且 $V_{\max} = v_{\mathrm{term}}$ 时，
  $$
  R_{\mathrm{head\text{-}on}} = d_{\mathrm{safe}} + \frac{v_{\mathrm{term}}^2}{a_{\max}} = d_{\mathrm{safe}} + \frac{L_{\mathrm{dom}}}{4}.
  $$
- **含单步控制延迟 $dt$ 的严格充分界**：若本拍允许先施加任意 $\|a_i\|_2 \le a_{\max,i}$ 持续 $dt$ 再执行满刹停，则单机最坏可达位移为
  $$
  \|v_i\|dt + \frac{1}{2}a_{\max,i}dt^2 + \frac{(\|v_i\| + a_{\max,i}dt)^2}{2a_{\max,i}} = \frac{\|v_i\|^2}{2a_{\max,i}} + 2\|v_i\|dt + a_{\max,i}dt^2,
  $$
  故含延迟的严格零漏检充分条件为
  $$
  R_{\mathrm{comm}} \ge R_{\mathrm{head\text{-}on}}^{(dt)} := d_{\mathrm{safe}} + \sum_{k \in \{i, j\}}\left(\frac{V_{\max, k}^2}{2 a_{\max, k}} + 2 V_{\max, k}\,dt + a_{\max, k}\,dt^2\right).
  $$
- **与 `stage7` 保守包围界及 `theory-note.md:212` 的核对**：[stage7_full_distributed.py:165-166](../legacy/stage7_full_distributed.py#L167-L168) 的过滤判据为
  $$
  R_{\mathrm{box}} = d_{\mathrm{safe}} + (\|v_i\| + \|v_j\|)\,t_{\max} + \frac{1}{2}(a_{\max,i} + a_{\max,j})dt(t_{\max} + dt) + 0.25, \quad t_{\max} = \max(t_i, t_j).
  $$
  在同质满速 $\|v_i\|=\|v_j\|=v_{\mathrm{term}}$ 时，$(\|v_i\|+\|v_j\|)t_{\max} = \frac{2 v_{\mathrm{term}}^2}{a_{\max}} = \frac{L_{\mathrm{dom}}}{2}$，**因漏掉了匀减速因子 $\frac{1}{2}$，比真实对头刹停距离大两倍**。需要指出：[theory-note.md:212](./theory-note.md#L212) 将 `d_safe + 2 v_term^2 / a_max` 写为“对头制动”，实为上述保守包围界的主项（真实对头满刹停为 $d_{\mathrm{safe}} + v_{\mathrm{term}}^2 / a_{\max}$）。数值对照如下（统一按 Stage 7 的 `(18, 18, 10)` 实际 `Grid3D` 自由体积 $L_{\mathrm{free}}$ 计算，$dt = 0.04\text{ s}$）：

| 场景（`(18,18,10)` 实测 $L_{\mathrm{free}}$） | $d_{\mathrm{safe}}$ | $a_{\max}$ | $v_{\mathrm{term}}$ | $R_{\mathrm{head\text{-}on}}$ | $R_{\mathrm{head\text{-}on}}^{(dt)}$ | `stage7` $R_{\mathrm{box}}(v_{\mathrm{term}})$ |
|---|---:|---:|---:|---:|---:|---:|
| `antipodal_swap` (`9.732 m`) | 0.72 | 4.5 | 3.309 | `3.153 m` | `3.697 m` | `5.975 m` |
| `narrow_passage` (`9.417 m`) | 0.60 | 4.5 | 3.255 | `2.954 m` | `3.489 m` | `5.696 m` |
| `maze_3d` (`9.331 m`) | 0.58 | 4.5 | 3.240 | `2.913 m` | `3.445 m` | `5.632 m` |
| `ergodic_search` (`9.610 m`) | 0.68 | 4.5 | 3.288 | `3.082 m` | `3.623 m` | `5.874 m` |
| `crossing_14_a3.2` (`9.732 m`) | 0.72 | 3.2 | 2.790 | `3.153 m` | `3.610 m` | `5.952 m` |

*(注：在 Stage 5b/6 的 `(24,24,12)` 网格上，`narrow_passage` / `maze_3d` / `ergodic_search` 的 $L_{\mathrm{free}}$ 分别为 `9.485 / 9.433 / 9.629 m`，$R_{\mathrm{head\text{-}on}}^{(dt)}$ 仅差 `1–3 cm`，分别为 `3.508 / 3.474 / 3.628 m`。)*

这也解释了为何 Stage 7 中 `R_comm = 4.0–4.5 m` 虽触发了保守包围计数的 `missed_pairs > 0`，但仍全部满足 `d_min >= d_safe`。

#### (d) 真四旋翼推力–倾角圆锥 SOCP 中的非凸 $T_{\min}$ 约束与内接球条件

对于真四旋翼平动动力学 $\dot{v}_i = \frac{T_i}{m_i} R_i e_3 - g e_3$，真实物理加速度集合为：

$$
\mathcal{U}_{\mathrm{quad}, i} = \left\{a_i \in \mathbb{R}^3 : \frac{T_{\min, i}}{m_i} \le \|a_i + g e_3\|_2 \le \frac{T_{\max, i}}{m_i},\; \|(a_i)_{xy}\|_2 \le \tan\theta_{\max}\,(a_{i, z} + g)\right\}.
$$

- 上界推力球 $\|a_i + g e_3\|_2 \le T_{\max,i}/m_i$ 与倾角圆锥 $\|(a_i)_{xy}\|_2 \le \tan\theta_{\max}(a_{i,z}+g)$ 均为**凸二阶锥约束**；
- 下界推力球外集 $\|a_i + g e_3\|_2 \ge T_{\min, i}/m_i$ 是开球补集，**严格非凸**，无法直接放入 SOCP。
- **保守凸化方案**：用线性半空间 $a_{i, z} + g \ge T_{\min, i}/m_i$ 替代之。由于 $\|a_i + g e_3\|_2 \ge a_{i, z} + g \ge T_{\min, i}/m_i$，可行域严格内缩（保持安全性与凸性），代价是削掉了大倾角低推力边缘区域。
- **与命题 4 后备动作的兼容性缺口**：设最大倾角 $\theta_{\max} \in (0, \pi/2)$ 且 $T_{\min, i} < m_i g < T_{\max, i}$。因重力偏置 $-g e_3$ 与倾角圆锥的存在，任意方向的 $-a_{\max,i}\hat{v}_i$ 一般不再属于 $\mathcal{U}_{\mathrm{quad}, i}$。若要原样复用定理 4b 的全方向直线刹停后备动作（且忽略姿态角速率滞后），须将 $a_{\max, i}$ 收紧为以原点为中心的最大内接球半径：
  $$
  a_{\mathrm{in}, i} = \min\!\left(\frac{T_{\max, i}}{m_i} - g,\; g - \frac{T_{\min, i}}{m_i},\; g\sin\theta_{\max}\right) > 0.
  $$
  验证对任意 $\|a\|_2 \le a_{\mathrm{in}, i}$ 均满足 $\mathcal{U}_{\mathrm{quad}, i}$ 及其线性化下界：(i) $\|a + g e_3\|_2 \le \|a\|_2 + g \le T_{\max, i}/m_i$；(ii) $a_z + g \ge g - \|a\|_2 \ge T_{\min, i}/m_i$（亦推出 $\|a + g e_3\|_2 \ge T_{\min, i}/m_i$）；(iii) 由 $\theta_{\max} \in (0, \pi/2)$ 知 $a_z + g \ge g(1 - \sin\theta_{\max}) > 0$，且由 Cauchy–Schwarz 得 $\|a_{xy}\|_2 \cos\theta_{\max} - a_z \sin\theta_{\max} \le \|a\|_2 \sqrt{\cos^2\theta_{\max} + \sin^2\theta_{\max}} = \|a\|_2 \le g\sin\theta_{\max}$，移项除以 $\cos\theta_{\max} > 0$ 即得 $\|a_{xy}\|_2 \le \tan\theta_{\max}\,(a_z + g)$（如 $\theta_{\max}=30^\circ$ 时 $g\sin\theta_{\max} \approx 4.91\text{ m/s}^2$）。同时真实姿态内环存在有限带宽与角速率约束，瞬时切换 $R_i$ 违背物理惯性，需额外引入姿态跟踪误差裕度或更高阶后备轨迹（目前**未建模、未验证**）。

#### (e) 与全局代数连通度 $\lambda_2(L)$ 约束的相互作用

对照 [stage33_distributed_and_conn.py:57-82](../legacy/stage33_distributed_and_conn.py#L59-L84) 与 [stage5c_all_coupled_stopcurve.py:508-516](../legacy/stage5c_all_coupled_stopcurve.py#L510-L518)，存在三项理论缺口：

1. **重特征值不可微性**：$\lambda_2(L(p))$ 仅在 Fiedler 特征值简单（$\lambda_2 < \lambda_3$）时可微；发生重特征值交叉时（高对称构型或接近断连），代码取单个 `evecs[:, 1]` 得到的梯度会发生跳变。
2. **遗漏二阶 Hessian 曲率项**：二阶系统对 $\lambda_2(p)$ 求二次时间导数得 $\ddot{\lambda}_2 = \nabla_p\lambda_2^\top a + v^\top \nabla_p^2\lambda_2\,v$；但 [stage5c_all_coupled_stopcurve.py:515](../legacy/stage5c_all_coupled_stopcurve.py#L517)（及 [stage5_unified_socp.py:378](../legacy/stage5_unified_socp.py#L380)）的约束行仅写了 $\nabla_p\lambda_2^\top a + 2\omega_0 \nabla_p\lambda_2^\top v + \omega_0^2(\lambda_2 - \lambda_{2,\mathrm{eps}}) \ge 0$，**缺失 $v^\top \nabla_p^2\lambda_2\,v$ 项**，因此并非严格的二阶 HOCBF。
3. **与避碰/避障安全集的不相容性**：后备动作 $a_i^*(v_i) = -a_{\max, i}\hat{v}_i$ 仅保证安全集 $\mathcal{S}$ 的前向不变性，**不保证** $\lambda_2(L) \ge \lambda_{2,\mathrm{eps}}$（凝聚力约束与绕柱分流/避障排斥直接冲突）。这与 [stage5c_ext.json](../outputs/stage5/stage5c_ext.json) 实测结果一致：`with_global_lambda2` 虽将连通率从 `8.6%` 提升至 `85.4%` 且 `infeas = 0/501`，但仍跌落至 `lam2_min = 0.017 < 0.35` 并伴随 `obs_min = -0.001`（分散式 Stage 5 版本则出现 `48/6012` 不可行与 `obs_min = -0.003`）。

### 4.5 零回退精确连续校验与割平面 SOCP（`cpp/include/hg/exact_stop_curve.hpp`）

上述 §4.4(a)–(b) 指出的两个离散缺口（$a=0$ 单次线性化的 $O(dt^2)$ 欠预测、以及 `13` 点均匀采样/端点障碍漏检），已在独立头文件 [cpp/include/hg/exact_stop_curve.hpp](../cpp/include/hg/exact_stop_curve.hpp) 中通过四步闭环消除：

1. **闭式三次导数求根**：在 $[0, dt]$（恒定加速度 $a_i$）与刹停三段 $[0, t_1], [t_1, t_2], [t_2, \infty)$ 上，平方间距 $\|r(s)\|_2^2$ 为四次多项式，其导数为三次多项式，由 `cubic_roots_in`（Cardano/三角公式 + 3 步 Newton 抛光）求得精确全局最小间距与时刻 $t^*$。
2. **1-Lipschitz 凸障碍分支定界与壁面顶点检查**：`exact_arc_obs_min` 利用 SDF 的 1-Lipschitz 性与二阶泰勒弧长上界 $d(p(t_m)) - (\|v(t_m)\|_2 \Delta + \frac{1}{2}\|a\|_2\Delta^2)$ 求至 `1e-7 m` 精度；`exact_arc_wall_min` 解析检查端点与二次抛物线极值点。
3. **连续审计 + 序贯割平面 + `a_brk` 切面刷新**：先以 $a_{\mathrm{ref}} = 0$ 线性化求解耦合 `QOCO`；审计 $[0, dt] \cup [dt, \infty)$ 精确连续最小净空（容差 `cert_tol = 1e-5 m`），若存在违约则追加精确切平面迭代（最多 `6` 轮）。若叠加切面因 $O(dt^2)$ 差产生冲突不可行，立即刷新至零 overshoot 离散后备动作 $a_i^{\mathrm{brk}} = -\min(a_{\max, i}, \|v_i\|_2/dt)\hat{v}_i$ 处的切面重新求解（消除此前 `a=0` 切面对真实可行 `a_brk` 的假拒）。末级保底沿凸线段 $[a_{\mathrm{brk}}, a]$ 做 16 步二分。
4. **实测核验（2026-12-23）**：
   - 在 **34 种子 × 5 场景 = `170` 次运行（`93,670` 控制步）** 审计中：**`tot_inf = 0`、`tot_bis = 0`**（仅 `8` 步触发 `a_brk` 切面刷新），全局连续最小余量为 `pair = -0.0100 mm`、`obs = -0.0095 mm`、`wall = -0.0295 mm`，`NP@7.2s = 34/34`、`MZ@19.36s = 34/34`、`CR_over_max = 0.0097 m`。
   - 在 `antipodal_swap_nocurl` 等全部核心场景上：`inf = 0`、`bis = 0`（此前 `legacy-13pt` 为 `inf = 1` 且步间微凹 `-2.82 mm`）。
5. **诚实保留的 ZOH 微缺口**：当 $0 < \|v_i\|_2 < a_{\max, i} dt$ 时，离散常值后备动作 $-v_i/dt$ 在单拍 $dt$ 内滑行 $\frac{1}{2}\|v_i\|_2 dt$，较连续刹停 $\frac{\|v_i\|_2^2}{2a_{\max, i}}$ 多出至多 $\frac{1}{8}a_{\max, i} dt^2$（$a_{\max}=4.5, dt=0.04$ 时为 `0.9 mm`）。在无阻尼满额 bang-bang 撞墙测试（外部基线 `SMC-2011 (bang-bang)`）中，该微缺口仍导致 `inf = 11`、`wall = -1.22 mm`；而在带阻尼 `SMC-2011 (damped)` 与全部 `Una` 场景上均已清零（`inf = 0`）。

---

## 附录：四命题证明成熟度总览

| 命题 | 严格成立的核心定理 | 主要缺口 / 实施审计发现 |
|---|---|---|
| **命题 1**（遗忘记忆） | 连续正归一化核、质量守恒、$\lambda\to\infty$ 极限；离散凸组合守恒与 ZOH 精确权重（2026-12-22 已对齐） | Gossip 行随机平均不保全局均值（度不均时非双随机） |
| **命题 2**（泊松、阻尼与 `N_sqrtConc_sat`） | $H^1_\diamond$ 存在唯一、$E = \frac{1}{2}\|\nabla\psi\|_{L^2}^2 \ge 0$；任意有界驱动与 `c_loc ≥ 2ω₀` 下 $v_{\mathrm{term}} = \frac{1}{2}\sqrt{a_{\max}L_{\mathrm{dom}}}$ 与 $s_{\mathrm{term}} = L_{\mathrm{dom}}/8$；均匀目标精确退化回 `2ω₀`；迹刚度量纲恒等式 $\mathrm{tr}(K_p)=s_i\omega_0^2 V_{\mathrm{free}}(\tilde\phi-\bar\rho)$ | `sat(grad psi)` **非保守**（$\nabla\times f_{\mathrm{sat}}\neq 0$），$\dot{H}$ 不定号；`f_gyro` 在 $0<\|v\|\le 10^{-4}$ 处非严格零功；`1e-8 I` 非纯零空间抵消；有限 $\lambda$ 下 $E$ 不单调；LaSalle 含鞍点/边界平衡点；全迹阻尼在低余维峰上略过阻尼 |
| **命题 3**（圆环内爆） | $R_{\min} = d_{\mathrm{safe}}/(2\sin(\pi/N))$；任意 3D 加速度下 $\min_i n_{i,i+1}^\top(a_i-a_{i+1}) \le 2a_{\max}\sin(\pi/N)$；对 $N\ge 3$ 严格 $< 2a_{\max}$，对 $N\ge 7$ 严格 $< a_{\max}$；$R_{\mathrm{brake}}^{\mathrm{ring}} = 2.177\text{ m}$ vs $R_{\mathrm{brake}}^{\mathrm{pair}} = 1.594\text{ m}$ | 仅限制瞬时平面正多边形；$N=12$ 精确比值为 `25.88%`（已更正）；3D 错层可随时间绕开 |
| **命题 4**（刹停曲线与 `exact_stop_curve`） | 联合 $C^{1,1}$ 正则性、$J_v$ 全谱与一致界；连续时间半群不变性与 $\mathcal{S}$ 联合递归可行；闭凸障支撑超平面下界；闭式三次根 + 1-Lipschitz 分支定界 + `a_brk` 刷新割平面达成 `0/93,670` 回退（170 次运行连续下界 `≥ -0.0295 mm`） | (a) `0 < ‖v‖ < a_max dt` 的离散 ZOH 滑行微缺口（≤ `0.9 mm`，仅在无阻尼 bang-bang 撞墙时触发）；(b) 旧版 `stop_curve.hpp` 仍保留 13 点采样作对照；(c) 有限通信严格零漏检充分界为 $R_{\mathrm{head\text{-}on}}^{(dt)}$（主项 $L_{\mathrm{dom}}/4$）；(d) $T_{\min}$ 非凸与内接球 $a_{\mathrm{in}}$；(e) $\lambda_2$ 缺 Hessian 且可与避障冲突 |
