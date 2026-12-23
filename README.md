<p align="center">
  <img src="docs/assets/una-hero.webp" alt="Una — Unified Field–Barrier Control" width="100%">
</p>

<h1 align="center">Una</h1>

<p align="center">
  三维二阶有界加速度多无人机集群的<strong>统一场–屏障控制框架</strong>（Unified Field–Barrier Control）<br>
  纯 C++20 + 静态内置 ANSI-C <code>QOCO v0.3.2</code> · 零任务启发式参数 · 无模式切换
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MITNC-1.0" src="https://img.shields.io/badge/license-MITNC--1.0-111827"></a>
  <a href="https://github.com/xirhxq/una/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/xirhxq/una/actions/workflows/ci.yml/badge.svg"></a>
</p>

---

**Una**（前实验代号 `HolyGrail2027` / `Limes`）将编队、覆盖、遍历探索、持续巡逻、驱赶（牧羊）、窄门穿越、未知迷宫、掉队增援、异构分工、对穿交会及连续任务转换，统一表达为同一套三维二阶方程：

1. **目标密度 $\tilde{\phi}_g(q,t)$ 与记忆遗忘率 $\lambda_g(t)$**：从 $\lambda = 0$（遍历探索）到 $0 < \lambda < \infty$（持续巡逻）再到 $\lambda \to \infty$（编队/追踪/对穿），由同一套守恒 ZOH 遗忘记忆连续涌现。
2. **纯 Neumann 泊松流场 + `N_sqrtConc_sat` 零启发式标称律**：消除 `1/N_g` 质量稀释（集中式取组规模 $N_g$，分布式 Gossip 取 1-hop 邻机数 $|N_i|$），并采用饱和泊松迹刚度阻尼 $c_{\mathrm{loc}} = 2\omega_0 \sqrt{\max(1, s_i V_{\mathrm{free}}\tilde{\phi}_g(p))}$；均匀目标下精确退化回 $2\omega_0$。
3. **闭式解析刹停曲线 + 精确欧氏球 SOCP**：以 13 点采样刹停曲线与三维加速度球 $\|a_i\|_2 \le a_{\max,i}$ 构成安全滤波器，支持集中式耦合 `QOCO` 与全分布式 `Gossip + 边共识 ADMM`（`warm_edge`）。

> **验证边界**：本仓库全部结果均来自**三维二阶质点离散仿真**（无姿态/电机推力耦合，不能外推为实飞或连续时间保证）。

## 快速开始（纯 C++20 引擎）

唯一依赖：CMake $\ge 3.18$ 与支持 C++20 / C11 的编译器。内置 `cpp/third_party/qoco`（[qoco-org/qoco](https://github.com/qoco-org/qoco) `v0.3.2`，BSD-3-Clause），克隆后无需额外拉取子模块即可直接构建。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 4 场景基准（12 组）、全量测试（37 组）、分布式 ADMM 通信轮数与 edge+dt2 实验（72 + 12 组）
mkdir -p outputs/cpp_bench outputs/cpp_full outputs/cpp_admm_study
./cpp/build/hg_bench outputs/cpp_bench/summary.json
./cpp/build/hg_suite outputs/cpp_full/summary.json
./cpp/build/hg_admm_study outputs/cpp_admm_study/summary.json
./cpp/build/hg_admm_study outputs/cpp_admm_study/edge_dt2.json --edge-dt2
```

完整架构、数学说明与实测边界见 [cpp/README.md](cpp/README.md)。理论笔记与证明草稿见 [docs/theory-note.md](docs/theory-note.md) 与 [docs/proofs.md](docs/proofs.md)。

### 关键仿真快照（`N_sqrtConc_sat`，`outputs/cpp_*`）

- **基准与全量（单核实时）**：`cpp_bench` 12 组全 `0` 回退（QOCO 求解 `22.8–217.0 μs/step`）；`cpp_full` 37 组单核 `2.6×–32.4× RT`，10/10 常规核心场景 `0` 回退，`narrow_passage` `14/14`（`3.96 s`）、`maze_3d` `12/12`（`9.48 s`）、`unknown_maze R=2.0..oracle` 全部 `12/12`、`crossing_14` 径向超调 `0.0097 m`（`gerr = 0.010 m`）。
- **连续变阵移动环（双报）**：默认 `0.65_smooth`（`speed_scale = 0.65` + `1.5 s` $C^1$ 平滑起步）`E = 0.00047`、`inf = 0`；保留原速压力对照 `grand_choreography_orig_speed`（`E = 0.00157`、`inf = 0`）。
- **已知边界**：`cpp_full` 中 7 条 `dt2=False` 基线存在 `-0.16` 至 `-3.29 mm` 离散擦边（启用 `dt2_margin=true` 后全部转为正净空）；`herding_3d` 末帧捕获 `6/10`–`7/10`（平均距目标 `6.42 → 1.31 m`）。

### 零回退精确连续 SOCP 与 11 篇权威外部基线对照

- **零回退验证（[cpp/include/hg/exact_stop_curve.hpp](cpp/include/hg/exact_stop_curve.hpp)）**：闭式三次导数求根 + 1-Lipschitz 凸障碍分支定界 + `a_brk` 切面刷新割平面，在 34 种子 × 5 场景 = **`170` 次运行（`93,670` 控制步）** 中达成 **`inf = 0`、`bis = 0`**（连续净空下界 `pair=-0.0100 mm`、`obs=-0.0095 mm`、`wall=-0.0295 mm`，`NP@7.2s=34/34`、`MZ@19.36s=34/34`），消除了此前 `antipodal_swap_nocurl` 的 `1/401` 回退。
- **外部基线对照（[docs/baselines.md](docs/baselines.md)，`109` 行，[outputs/cpp_baselines/summary.json](outputs/cpp_baselines/summary.json)）**：在同一三维二阶欧氏球动力学与同一连续审计器下对照 11 篇 Crossref 核验权威方法（`CBF-2017`、`HOCBF-2022`、`BackupCBF-2021`、`ORCA-3D`、`BVC-3D`、`APF-1986`、`Flock-2006`、`HEDAC-2017`、`SMC-2011`、`Lloyd-CVT`、`Strömbom-2014`）。`Una` 是唯一不换算法、不调任务参数且全任务 `inf = 0` 的框架；各专项基线在各自窄任务上的领先项（如 `HEDAC-2017` 持续巡逻 `tv=0.042` 与移动环 `0.31 m`、`SMC-2011 (damped)` 静态遍历 `E_s=4.10e-6`、`ORCA-3D` 调准 `τ` 后空旷对穿 `3–8 ms`）亦完整公开。

## 技术论文（IEEE 双栏，GitHub Release）

- **PDF 下载**：[Release `v1.1.0-paper` — `main.pdf`](https://github.com/xirhxq/una/releases/tag/v1.1.0-paper)（12 页英文 IEEEtran；为保持 `main` 精简，编译后的 `paper/main.pdf` 仅作为 Release 资产挂载，不入库）。
- **源码与复现**：`paper/main.tex`、`paper/refs.bib`、`paper/figures/`（13 张独立 `pdfcrop` 矢量 PDF）、`paper/scripts/plot_figures.py`、`paper/build.sh`；数据导出入口 `cpp/src/hg_paper_export.cpp` → `outputs/paper_data/`（10 种子 × 11 任务 + 7 组轨迹 JSON）。
- **核心结论**：在 11 任务 × 10 种子外部对比（510 次运行，另有 10 次单次 13 点线性化消融）下，`Una (exact-SCP)` 达成 **`0/61,610` 求解回退、`109/110` 适应率**（唯一未达标为 `persistent_patrol` seed 102 的 `TV=0.356 > 0.30`，`infeas=0`），并诚实以 `★` 标注各专项基线在窄任务指标上的优势。

## 宣传片离线重建源码（仓库不含 `.mp4`）

为保持仓库精简，成片 `.mp4` 不入库，**完整离线重建源码与 CC0 共用音色库均已保留**：

- **`Una` 主宣传片（176 s，1080p60）**：[film/una/README.md](film/una/README.md) · `film/una/rebuild.py`（C++ + Embree 4 光线追踪 + 原创 88 小节配乐，依赖 `cpp/` 与 `film/v2/assets/orchestra.flac`）
- **早期 `Limes` 影片源码归档**：`film/v2/`（第二版 C++/Embree 源码与共用 CC0 音色切片 `orchestra.flac` / `orchestra.json`）、`film/blender/`、`film/audio/`、`film/brand/`（初版 Blender 源码）

## 目录结构

```text
.
├── cpp/                  # 纯 C++20 引擎、内置 QOCO v0.3.2 与 5 个基准/对照/导出入口
├── docs/                 # 理论笔记、证明草稿、外部基线报告与主视觉横幅 (docs/assets/una-hero.webp)
├── film/                 # 宣传片离线构建源码 (una/, v2/, blender/, audio/, brand/)
├── experiments/          # 对照实验复现脚本 (una-trajectories/)
├── legacy/ & hg/         # 早期 Python 阶段参考脚本（供 docs/ 锚点回溯）
├── outputs/              # 基线汇总 JSON（不含 .mp4 / .npz / .png）
├── .github/workflows/    # C++20 跨平台编译与 hg_bench smoke CI
├── LICENSE               # MITNC-1.0（LicenseRef-MITNC-1.0）
├── THIRD_PARTY_NOTICES.md
└── CITATION.cff
```

## AI 辅助声明、致谢与协议

- 本项目是一次 AI 辅助科研（AI4S）实验：算法设计与验证由 Gemini 4 Neon 辅助完成，宣传片与主视觉由 GPT-6.3 Astra 负责设计制作，代码归档与核验由 Gemini Helium 辅助完成。
- 第三方组件与音色授权（`QOCO v0.3.2` BSD-3-Clause、`QDLDL` Apache-2.0、`SuiteSparse AMD` BSD-3-Clause、`VSCO 2 CE` CC0-1.0）详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 许可协议：[MITNC-1.0](LICENSE)（自定义 source-available 协议：对 Anthropic PBC / Claude 以外的所有人授予类 MIT 权限；非 OSI 认证）。
