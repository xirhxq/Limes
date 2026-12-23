# 外部基线公平对照与权威文献（C++20，`109` 行）

本页汇总 `Una` 与 **11 篇经 Crossref API 核验的高引权威基线方法** 在同一三维二阶欧氏球动力学（$\dot p = v,\ \dot v = a,\ \|a\|_2 \le a_{\max},\ dt = 0.04\text{ s}$）、同一障碍几何、同一初值及**同一精确连续步间净距审计器**（[exact_stop_curve.hpp](../cpp/include/hg/exact_stop_curve.hpp)）下的公平对照结果。

- 复现入口：[baselines.hpp](../cpp/include/hg/baselines.hpp)、[hg_baselines_main.cpp](../cpp/src/hg_baselines_main.cpp)
- 原始数据：[outputs/cpp_baselines/summary.json](../outputs/cpp_baselines/summary.json)（`109` 行）
- 复现命令：`cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build --target hg_baselines -j && ./cpp/build/hg_baselines outputs/cpp_baselines/summary.json`

## 1. 对照文献清单（Crossref 核验 DOI）

1. **Wang, Ames & Egerstedt (2017)**, *Safety Barrier Certificates for Collisions-Free Multirobot Systems*, IEEE Trans. Robot., [`10.1109/TRO.2017.2659727`](https://doi.org/10.1109/TRO.2017.2659727) (`CBF-2017`)
2. **Xiao & Belta (2022)**, *High-Order Control Barrier Functions*, IEEE Trans. Automat. Contr., 67(7):3655–3662, [`10.1109/TAC.2021.3105491`](https://doi.org/10.1109/TAC.2021.3105491) (`HOCBF-2022`)
3. **Chen, Singletary & Ames (2021)**, *Guaranteed Obstacle Avoidance for Multi-Robot Operations With Limited Actuation: A Control Barrier Function Approach*, IEEE Control Syst. Lett., 5(1):127–132, [`10.1109/LCSYS.2020.3000748`](https://doi.org/10.1109/LCSYS.2020.3000748) (`BackupCBF-2021`)
4. **van den Berg, Guy, Lin & Manocha (2011)**, *Reciprocal n-Body Collision Avoidance*, Springer Tracts in Advanced Robotics, [`10.1007/978-3-642-19457-3_1`](https://doi.org/10.1007/978-3-642-19457-3_1) (`ORCA-3D`)
5. **Zhou, Wang, Bandyopadhyay & Schwager (2017)**, *Fast, On-line Collision Avoidance for Dynamic Vehicles Using Buffered Voronoi Cells*, IEEE Robot. Autom. Lett., [`10.1109/LRA.2017.2656241`](https://doi.org/10.1109/LRA.2017.2656241) (`BVC-3D`)
6. **Khatib (1986)**, *Real-Time Obstacle Avoidance for Manipulators and Mobile Robots*, Int. J. Robot. Res., 5(1):90–98, [`10.1177/027836498600500106`](https://doi.org/10.1177/027836498600500106) (`APF-1986`)
7. **Olfati-Saber (2006)**, *Flocking for Multi-Agent Dynamic Systems: Algorithms and Theory*, IEEE Trans. Automat. Contr., [`10.1109/TAC.2005.864190`](https://doi.org/10.1109/TAC.2005.864190) (`Flock-2006`)
8. **Ivić, Crnković & Mezić (2017)**, *Ergodicity-Based Cooperative Multiagent Area Coverage via a Potential Field*, IEEE Trans. Cybern., [`10.1109/TCYB.2016.2634400`](https://doi.org/10.1109/TCYB.2016.2634400) (`HEDAC-2017`)
9. **Mathew & Mezić (2011)**, *Metrics for ergodicity and design of ergodic dynamics for multi-agent systems*, Physica D, [`10.1016/j.physd.2010.10.010`](https://doi.org/10.1016/j.physd.2010.10.010) (`SMC-2011`)
10. **Cortés, Martínez, Karatas & Bullo (2004)**, *Coverage Control for Mobile Sensing Networks*, IEEE Trans. Robot. Automat., 20(2):243–255, [`10.1109/TRA.2004.824698`](https://doi.org/10.1109/TRA.2004.824698) (`Lloyd-CVT`)
11. **Strömbom et al. (2014)**, *Solving the shepherding problem: heuristics for herding autonomous, interacting agents*, J. R. Soc. Interface, [`10.1098/rsif.2014.0719`](https://doi.org/10.1098/rsif.2014.0719) (`Strömbom-2014`)

> **公平性口径**：（a）在 `narrow_passage` / `maze_3d` 上，为 `CBF-2017`、`HOCBF-2022`、`ORCA-3D`、`BVC-3D`、`APF-1986` 均提供了 `Una` 的泊松梯度引导，避免把“无全局规划”误算成避碰算法劣势；（b）在 `ergodic_search`、`persistent_patrol`、`grand_choreography`、`dropout_join`、`heterogeneous_dual`、`herding_3d` 上，`HEDAC-2017`、`SMC-2011`、`Lloyd-CVT`、`Strömbom-2014` 均复用完全相同的 `exact-SCP` 安全滤波器以单独隔离标称控制律；（c）`ORCA-3D` 覆盖 `τ ∈ {1.5, 2.5, 4.0}` 与 `τ_trk ∈ {0.10, 0.20, 0.35}`。

## 2. 导航与对称对穿（摘要表；完整扫参请见 `summary.json`）

| 场景 | 方法 | `inf` | 连续 `pair` / `obs` / `wall` 下界 (mm) | 任务指标 | 实时倍率 |
| --- | --- | ---: | --- | --- | ---: |
| `antipodal_swap_curl` | **`Una (exact-SCP)`** | **0** | `-0.01` / — / `+1656.44` | `gerr = 0.0102` | `6.9×` |
| | `Una (legacy-13pt)` | 0 | `-2.31` / — / `+1677.63` | `gerr = 0.0102` | `7.0×` |
| | `CBF-2017 (PD, h3 / h1)` | 12 / 114 | `+3.08` / **`-682.45`** | `gerr = 0.0124 / 0.0220` | `73.3 / 14.2×` |
| | `CBF-2017 (Una-nom, h3)` | 0 | `+17.26` / — / `+1757.23` | `gerr = 0.0102` | `6.9×` |
| | `HOCBF-2022 (PD, a=w0 / 2w0)` | 0 / 0 | `+11.74` / `+1.49` | `gerr = 0.3520 / 0.0637` | `152 / 195×` |
| | `HOCBF-2022 (Una, a=2w0)` | 0 | `+53.80` / — / `+1757.23` | `gerr = 0.0102` | `6.0×` |
| | `BackupCBF-2021 (0.8s, 8)` | 3 | `-3.76` / — / `+1757.23` | `gerr = 0.0102` | `6.6×` |
| | `ORCA-3D (t=1.5 / 2.5 / 4.0)` | 0 | `0.00 / +97.53 / +49.65` | `4.5306 (死锁)` / `0.0000` / `0.0000` | `3466–5271×` |
| | `ORCA-3D (t=2.5, trk=0.10 / 0.35)` | 0 | `+1.95 / +5.06` | `0.1503 / 0.2753` | `3326–5019×` |
| | `BVC-3D (PD)` | 0 | `+0.02` / — / `+1757.23` | `4.4514 (死锁)` | `130×` |
| | `APF-1986` | 0 | **`-151.65`** / — / **`-456.97`** | `gerr = 0.1239` | `10754×` |
| | `Flock-2006` | 0 | **`-540.25`** / — / `+1757.23` | `4.4224 (死锁)` | `9831×` |
| `antipodal_swap_nocurl` | **`Una (exact-SCP)`** | **0** | `-0.01` / — / `+1458.65` | `gerr = 0.0102` | `6.2×` |
| | `Una (legacy-13pt)` | 1 | `-2.82` / — / `+1453.67` | `gerr = 0.0102` | `6.4×` |
| | `BackupCBF-2021 (0.8s, 8)` | **28** | **`-562.81`** / — / `+1336.62` | `gerr = 0.0102` | `6.4×` |
| `crossing_14_a3.2` | **`Una (exact-SCP)`** | **0** | `-0.01` / — / `+1609.34` | `gerr = 0.0096` | `5.0×` |
| | `CBF-2017 (PD, h3 / h1)` | 16 / 122 | `+4.44` / **`-616.07`** | `gerr = 0.0848 / 0.0797` | `43.6 / 10.3×` |
| | `HOCBF-2022 (PD, a=w0 / 2w0)` | 0 / 0 | `+4.80` / `+0.50` | `gerr = 3.5307 / 0.8127` | `93.0 / 112×` |
| | `BackupCBF-2021 (0.8s, 8)` | 2 | `-2.39` / — / `+1609.34` | `gerr = 0.0096` | `5.1×` |
| | `ORCA-3D (t=1.5 / 2.5 / 4.0)` | 0 | `+0.21 / +0.22 / +105.73` | `0.0000` / `4.9429 (死锁)` / `0.5257` | `2024–4170×` |
| | `ORCA-3D (t=2.5, trk=0.35)` | 0 | **`-7.42`** / — / `+530.08` | `0.0000` | `3706×` |
| | `BVC-3D (PD)` | 0 | `+1.65` / — / `+1609.34` | `4.9395 (死锁)` | `105×` |
| | `APF-1986` / `Flock-2006` | 0 | **`-226.85 / -536.14`** | `0.4955 / 4.8343` | `8612 / 7132×` |
| `narrow_passage` | **`Una (exact-SCP)`** | **0** | `-0.01` / `+17.13` / `+161.66` | **`14/14 (3.96 s)`** | `19.3×` |
| | `CBF-2017 (Pois, h3 / h1)` | 0 | `+37.67 / +55.88` | `14/14 (4.04 / 4.36 s)` | `18.0 / 18.2×` |
| | `HOCBF-2022 (Pois, a=w0 / 2w0)` | 0 | `+225 / +224` | `14/14 (12.72 / 6.80 s)` | `10.1 / 13.3×` |
| | `HEDAC-2017 (a=0.10L)` | 0 | `-0.01` / `+41.96` / `+424.85` | **`14/14 (2.76 s)`** | `7.2×` |
| | `ORCA-3D (t=2.5, trk=0.10 / 0.20)` | 0 | **`-4.41 / -14.04`** | `14/14 (10.96 / 13.68 s)` | `10.3 / 10.5×` |
| | `ORCA-3D (t=4.0)` | 0 | `+77.69` / `+243.17` | `9/14` | `10.3×` |
| | `BVC-3D (PD)` | 0 | `+121.06` / `+78.86` | `14/14 (18.12 s)` | `10.4×` |
| | `APF-1986` / `Flock-2006` | 0 | obs **`-244.12 / -750.00`** | `14/14 (4.96 / 2.96 s)` | `17.2 / 22.3×` |
| `maze_3d` | **`Una (exact-SCP)`** | **0** | `+72.26` / `+44.23` / `+38.56` | **`12/12 (9.48 s)`** | `11.6×` |
| | `CBF-2017 (Pois, h3 / h1)` | 0 | `+69.22 / +184.96` | `12/12 (10.00 / 9.88 s)` | `12.0 / 11.9×` |
| | `HOCBF-2022 (Pois, a=w0 / 2w0)` | 0 | `+278 / +294` | `12/12 (16.60 / 10.36 s)` | `7.9 / 11.0×` |
| | `HEDAC-2017 (a=0.10L)` | 0 | `-0.01` / `-0.01` / `-0.00` | `9/12` | `6.3×` |
| | `ORCA-3D (t=1.5)` / `(t=2.5,trk=0.35)` | 0 | obs **`-27.59`** / wall **`-16.46`** | `12/12 (10.16 / 15.12 s)` | `7.7 / 7.5×` |
| | `BVC-3D (PD)` | 0 | `+320.00` / `+254.73` | **`1/12`** | `7.3×` |
| | `APF-1986` / `Flock-2006` | 0 | obs **`-263.70 / -630.00`** | `12/12 (10.80 / 5.80 s)` | `12.1 / 20.8×` |

## 3. 遍历覆盖、持续巡逻、动态变阵与三维牧羊

| 任务 | 方法 | `inf` | `E_Pois` | `E_SMC` | `J_CVT` | 关键任务指标 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `ergodic_search` (`λ=0`) | **`Una (exact-SCP)`** | **0** | `0.00029` | `6.13e-6` | `5.724` | `vis = 57.8%` |
| | `HEDAC-2017 (a=0.10L / 0.25L)` | 0 | `0.00041 /` **`0.00024`** | `1.05e-5 / 6.62e-6` | `6.018 / 6.532` | `vis = 52.7% / 55.0%` |
| | `SMC-2011 (bang-bang)` | 11 | `0.00115` | `2.87e-5` | `6.453` | `vis =` **`66.4%`** (`wall -1.22 mm`) |
| | `SMC-2011 (damped)` | 0 | **`0.00024`** | **`4.10e-6`** | `5.880` | `vis = 55.5%` |
| | `Lloyd-CVT` | 0 | `0.00271` | `5.19e-5` | **`4.684`** | `vis = 9.7%` |
| `persistent_patrol` (`λ=0.25`) | **`Una (exact-SCP)`** | **0** | `0.00688` | `2.22e-4` | `10.680` | `tv = 0.223 [0.51, 0.08, 0.41]`, **`vis = 51.8%`** |
| | `HEDAC-2017 (a=0.10L)` | 0 | `0.00280` | `6.74e-5` | `9.308` | **`tv = 0.042 [0.46, 0.31, 0.23]`**, `vis = 26.6%` |
| | `SMC-2011 (damp, λ=0.25 / 0.00)` | 0 | **`0.00216`** / `0.00303` | `3.94e-5 /` **`3.61e-6`** | `8.901 / 10.219` | `tv = 0.148 / 0.118`, `vis = 48.0% / 46.4%` |
| | `Lloyd-CVT` | 0 | `0.01063` | `1.70e-4` | **`6.238`** | `tv = 0.182`, `vis = 4.8%` |
| `grand_choreography` | **`Una (exact-SCP)`** | **0** | **`0.00043`** | — | `1.803` | **`dual 18/18 (0.056 m)`**, `mov 1.062 / 0.547 m` |
| | `HEDAC-2017 (a=0.10L)` | 0 | `0.00064` | — | `1.739` | `dual 18/18 (0.081 m)`, **`mov 0.313 / 0.307 m`** |
| | `Lloyd-CVT (kp=2w0² / 4w0²)` | 0 | `0.00938 / 0.00843` | — | `1.757 /` **`1.677`** | `dual 13–15/18`, `mov end = 5.05 / 4.92 m` |
| `dropout_join` | **`Una (exact-SCP)`** | **0** | **`0.00052`** | — | **`0.792`** | **`dj_tail = 0.072 m`** |
| | `HEDAC-2017 (a=0.10L)` | 0 | `0.00057` | — | `0.799` | `dj_tail = 0.245 m` |
| | `Lloyd-CVT (kp=2w0² / 4w0²)` | 0 | `0.00152 / 0.00089` | — | `0.887 / 0.859` | `dj_tail = 2.674 / 1.941 m` |
| `heterogeneous_dual` | **`Una (exact-SCP)`** | **0** | **`0.00474`** | — | `9.908` | — |
| | `HEDAC-2017 (a=0.10L)` | 0 | `0.00996` | — | `9.334` | — |
| | `Lloyd-CVT (kp=2w0² / 4w0²)` | 0 | `0.01339 / 0.01192` | — | `8.692 /` **`8.638`** | — |
| `herding_3d` | **`Una (exact-SCP)`** | **0** | — | — | — | **`6.42 → 1.31 m (6/10)`** |
| | `Strömbom-2014 (r_a=0.90 / 0.70)` | 0 | — | — | — | `1.79 m (3/10)` / `2.56 m (2/10)` |

## 4. 诚实结论：优势与短板

- **外部基线占优的单项指标**：`HEDAC-2017`（单位归一化满额加速度驱动）在 `persistent_patrol` 占空比偏差（`tv = 0.042` vs `0.223`）、`grand_choreography` 移动环追踪（`0.313 / 0.307 m` vs `1.062 / 0.547 m`）和 `narrow_passage` 过门速度（`2.76 s` vs `3.96 s`）上明显更快/更准；`SMC-2011 (damped)` 在静态 `ergodic_search` 上 `E_s = 4.10e-6` 与 `E_p = 0.00024` 略优于 `Una`（`6.13e-6 / 0.00029`）；`ORCA-3D` 调准 `(τ, τ_trk)` 后在空旷对穿最快（`3–8 ms`、`gerr = 0.0000`）；`Lloyd-CVT` 在静态 `J_CVT` 目标上最低。
- **`Una` 的核心不可替代性**：唯一**不更换算法、不调任务参数 `τ/γ/k_p/α`、且全任务族 `inf = 0`** 的统一框架。屏蔽泊松的 `HEDAC-2017` 在深 S 迷宫 `maze_3d` 因指数衰减仅过 `9/12`（`Una` 纯 Neumann `12/12`）；数值 rollout `BackupCBF-2021` 在零旋度对称环崩溃至 `inf=28, -562.81 mm`（`Una exact-SCP` `inf=0, -0.01 mm`）；`ORCA-3D` 对 `(τ, τ_trk)` 极度敏感，在死锁与碰撞（`-14.04 / -27.59 mm`）之间摇摆；`CBF-2017 (PD)` 在对称环出现 `inf = 12–122`；`BVC-3D` 死锁且迷宫 `1/12`；`APF-1986` 与 `Flock-2006` 在有界二阶动力学下严重碰撞；`Lloyd-CVT` 无法做遍历覆盖且动态任务严重滞后。
