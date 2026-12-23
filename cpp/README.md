# Una — Standalone C++20 Core

零启发式、零 Python 运行时依赖、零 Eigen 依赖的三维二阶多无人机统一场–屏障控制框架（Unified Field–Barrier Control）。使用 **C++20** 实现并静态链接纯 ANSI-C **QOCO v0.3.2**（BSD-3-Clause）作为精确欧氏球 SOCP 求解器。

## 数学核心（无模式切换）

每个场景仅由三元组 $(\tilde{\phi}_g(q,t),\ \lambda_g(t),\ v_g^{\mathrm{flux}}(q,t))$ 与物理边界（自由空间、$d_{\mathrm{safe}}$、$r_{\mathrm{safe}}$、$a_{\max,i}$、$dt$）定义：

1. **精确 ZOH 遗忘记忆密度** $\bar{\rho}_\lambda$（`include/hg/field.hpp`）：覆盖各态历经搜索（$\lambda=0$）、持续巡逻（$0<\lambda<\infty$）与瞬时编队（$\lambda\to\infty$）。
2. **纯 Neumann 泊松势场** $-\Delta\psi = \tilde{\phi} - \bar{\rho}_\lambda$，$\partial_n\psi=0$（Jacobi-PCG，支持障碍物在线发现与图重映射 `rebuild_from_occ`）。
3. **零启发式 `N_sqrtConc_sat` 二阶标称动力学**（`include/hg/runner.hpp`）：
   - 物理派生量：$\sigma = d_{\mathrm{safe}}/2$、$\omega_0 = \sqrt{a_{\max}/L_{\mathrm{dom}}}$、$F_{\mathrm{scale}} = a_{\max} L_{\mathrm{dom}}^2$；
   - 消除 `1/N_g` 质量稀释：$f_{\mathrm{pois}} = n_{\mathrm{eff}} F_{\mathrm{scale}} \nabla\psi$（集中式取组规模 $N_g$，分布式 Gossip 取 1-hop 邻机数 $|N_i|$，单机任务取 $1$），饱和因子 $s_i = \min(1, a_{\max}/\|f_{\mathrm{pois}}\|_2)$，$f_{\mathrm{drv}} = s_i f_{\mathrm{pois}}$；
   - 饱和泊松迹刚度阻尼：$c_{\mathrm{loc}} = 2\omega_0 \sqrt{\max(1, s_i V_{\mathrm{free}}\tilde{\phi}_g(p))}$（均匀目标精确退化回 $2\omega_0$，无需 `/8` 等经验常数；$a_{\mathrm{nom}} = f_{\mathrm{drv}} + f_{\mathrm{gyro}} - c_{\mathrm{loc}} v$）。
4. **闭式解析刹停曲线 + 精确欧氏球 SOCP**（`include/hg/stop_curve.hpp`、`src/socp_qoco.cpp`）：
   - 13 点均匀采样刹停轨迹，避免凸障碍物中段穿模；
   - 支持集中式耦合 QOCO（任意元数约束行）及全分布式 `Gossip + 边共识 ADMM + 局部 QOCO`（热启动、超松弛 $\alpha$、局域边自适应 / 全局自适应 $\rho$）；
   - `dt2_margin` 选项：$e_{\mathrm{obs}}=\tfrac{1}{2}a_{\max,i}dt^2$，$e_{\mathrm{pair}}=\tfrac{1}{2}(a_{\max,i}+a_{\max,j})dt^2$；
   - `connectivity`（`with_global_lambda2`）采用零参数 `hess=0` 软连通优先偏移 + 硬安全 SOCP，避免连通性与避障冲突。

## 目录结构

```text
cpp/
├── CMakeLists.txt             # UNA_ENABLE_NATIVE_OPT (default OFF)
├── README.md
├── third_party/qoco/          # Vendored ANSI-C QOCO v0.3.2 (BSD-3-Clause)
├── include/hg/
│   ├── math3d.hpp             # Vec3, Mat3, Rodrigues rotation, ball projection
│   ├── field.hpp              # Box/Cylinder SDF, Grid3D (+sample_scalar), Neumann PCG, ZOH memory
│   ├── stop_curve.hpp         # Analytic brake-to-rest curve & 13-pt linearized halfspaces
│   ├── socp_qoco.hpp          # Coupled & local ball SOCP interface
│   ├── admm.hpp               # Distributed edge-consensus ADMM (warm, over-relax, adapt rho)
│   ├── connectivity.hpp       # Graph stats & pure C++ Jacobi lambda_2(L) eigensolver
│   ├── scenarios.hpp          # All 11 core scenarios (incl. 0.65_smooth + orig stress) & herding
│   └── runner.hpp             # Unified simulator (core, unknown_maze, gossip, connectivity)
└── src/
    ├── socp_qoco.cpp          # Direct ANSI-C QOCO CSC wrapper (arbitrary-arity rows)
    ├── bench_main.cpp         # 12-run benchmark
    ├── hg_suite_main.cpp      # 37-run full suite (all core + stress + extended + dt2 + s_glob)
    ├── hg_admm_study_main.cpp # Communication-budget K sweep + edge+dt2 verification
    └── hg_film_export.cpp     # 9-scenario film data exporter
```

## 构建与运行

唯一依赖：CMake $\ge 3.18$ 与支持 C++20 / C11 的编译器。默认关闭 `-march=native` 以保证可移植构建；本机压测可显式开启 `-DUNA_ENABLE_NATIVE_OPT=ON`。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 1. 4 场景基准（集中式 QOCO + 分布式 ADMM cold/warm，12 组）
mkdir -p outputs/cpp_bench
./cpp/build/hg_bench outputs/cpp_bench/summary.json

# 2. 全量 37 组测试（11 核心 + orig_speed 压力对照 + unknown_maze + gossip + connectivity + dt2 + s_glob）
mkdir -p outputs/cpp_full
./cpp/build/hg_suite outputs/cpp_full/summary.json

# 3. 分布式 ADMM 通信轮数与加速变体对比（72 组 / 12 组 edge+dt2）
mkdir -p outputs/cpp_admm_study
./cpp/build/hg_admm_study outputs/cpp_admm_study/summary.json
./cpp/build/hg_admm_study outputs/cpp_admm_study/edge_dt2.json --edge-dt2
```

> 默认分布式配置：`RunOptions` 默认采用 **100% 局部、零全局通信** 的 `warm_edge`（`alpha = 1.0`, `AdmmAdaptMode::Edge`, `admm_rho = 1.0`）。在 `K = 50`、`edge + dt2` 下：`antipodal_swap_curl` 违约 `0.60 mm`（`d = 0.7272`, `gerr = 0.010`, `cap = 10/41`）、`crossing_14_a3.2` `0.24 mm`（`d = 0.7251`, `gerr = 0.010`, `cap = 10/88`）、`narrow_passage` `0.20 mm`（`14/14`, `obs = +0.0028`, `cap = 1/29`）、`maze_3d` `0.00 mm`（`12/12`, `obs = +0.0255`, `cap = 0/3`）。

## 最新验证快照（`N_sqrtConc_sat`）

- **`outputs/cpp_bench/summary.json`（12 组全 `0` 回退）**：集中式 QOCO 求解 `22.8–217.0 μs/step`（`5.1×–20.4× RT`），`narrow_passage` `14/14`（`3.96 s`）、`maze_3d` `12/12`（`9.48 s`）、`antipodal_swap_curl` 与 `crossing_14_a3.2` `gerr = 0.010 m`。
- **`outputs/cpp_full/summary.json`（37 组单核均 `2.6×–32.4× RT`）**：10/10 常规核心场景 `0` 回退；`grand_choreography`（默认 `0.65_smooth`）`E = 0.00047`、`inf = 0`，原速压力对照 `grand_choreography_orig_speed` `E = 0.00157`、`inf = 0`；`unknown_maze R=2.0..oracle` 全部 `12/12`（`R=2.0 + dt2`: `obs = +0.0004`）；`gossip R=2.5 + dt2`: `E = 0.00052`, `obs = +0.0036`；`connectivity with_global_lambda2 (+dt2)`: `inf = 0`, `obs = +0.0021`, `conn = 35.7%`。

## 已知边界与诚实说明

- **随机序列差异**：`narrow_passage`、`grand_choreography`、`herding_3d` 的微扰使用 `std::mt19937_64`（与 `legacy/` Python 参考脚本的 NumPy `PCG64` 范围一致但序列不同）。
- **`antipodal_swap_nocurl`**：零旋度精确对称下仍保留 `1/401` 步线性化回退（`gerr = 0.010`, `d = 0.7179` / `dt2=true` 时严格正间距）。
- **`herding_3d`**：`N_sqrtConc_sat` 下捕获 `7/10`（平均距目标从 `6.42 m` 收拢至 `1.31 m`；球外 3 颗距球边界 `8.5–11.8 cm`）。
- **无 `dt2_margin` 的 7 条微擦边**：`outputs/cpp_full/summary.json` 中 7 条 `dt2=False` 基线存在 `-0.16 mm` 到 `-3.29 mm` 离散擦边，启用 `dt2_margin=true` 后全部转为正净空。
- **单核定位**：全部仿真与求解均为离散模型数值验证，不能外推为实飞或连续时间保证。
