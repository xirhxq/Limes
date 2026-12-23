# Limes · 第二版

[直接播放 72 秒成片](../../outputs/film/limes_v2_1080p60.mp4) · 1920 × 1080 · 60 fps · H.264 High 4.2 · Rec.709 · AAC 立体声 48 kHz

十四架无人机要与对面的同伴交换位置。假如全部走直线，它们会同时经过圆心。影片从这一个问题出发，先看场怎样指引方向，再把两条相邻航迹放大，看屏障如何提前考虑制动距离。镜头最后拉回同一个圆，显出十四条错开的航迹。全片无旁白。

## 画面和数据的关系

| 片中时间 | 画面 | 根据 |
| --- | --- | --- |
| 0–10 秒 | 旋翼轴承上的刻度变为机群圆盘 | 交会场景的初始队形。向心直线展示待解决的问题 |
| 10–18 秒 | 圆心展开，隆起成环形曲面 | 环形目标密度的示意截面，高度与宽度随镜头变化 |
| 18–32 秒 | 三面玻璃墙升起，流线弯入宽 2.10 米的通道 | `narrow_passage` 在仿真 2.00 秒的部分流线。镜头跟随编号 3 的飞机穿过开口 |
| 32–45 秒 | 目标环接成起飞阵列，制动位置逐个显现 | 回到 `crossing_14`。取编号 5、6 的飞机，依次画出同步制动预测 |
| 45–62 秒 | 相交的预测球面过渡到分开的实际轨迹，镜头再拉远 | 受控仿真采样及其插值。彩带呈现航迹，宽度用于辨认 |
| 62–72 秒 | 光点沿圆周延展，三条玻璃带合为片标 | 片尾造型动画 |

两个场景各自运行，32 秒处通过构图连接。机号从 0 起算。影片对仿真时钟做了变速和停留，位置与速度使用三次 Hermite 插值。飞机外形、姿态、玻璃、景深、刻度和照明用于讲解。

### 怎样读片中的两个距离

- **0.693 m** 是一次假设。在交会场景的 1.64 秒，两机若先按当前速度前进一个控制步长（0.04 秒），再各以 3.2 m/s² 沿速度反方向制动，取 13 个同步时刻，最小中心距出现在最后一个样点。参见 [brk_pos_and_M](../../cpp/include/hg/stop_curve.hpp) 和 [brakes](src/cross.py)。
- **0.725 m** 是受控仿真记录的全队最小采样中心距。导出器给出 `min_pair_global = 0.725120` 与 `closest_rec_idx = 70`（2.80 秒）。画面继续跟随同一对飞机，它们此刻的距离及自身最小距离按毫米显示也都是 0.725 米。导出器先求极值，随后以四位小数写出坐标，重排舍入后的坐标可能改变极值所在的时刻与机对。
- **0.720 m** 是交会场景的名义中心距阈值 `d_safe`。球半径取其一半。控制器还使用 `dt²` 补偿，本例为 0.00512 米。窄门场景另有自己的阈值 0.600 米。这些数字仅描述指定的离散仿真，不能外推为实飞或连续时间保证。

## 使用与重建

从仓库根目录执行。只看成片无需安装制作环境。第一条命令只检查已交付文件，第二条在临时目录重新导出数据并试渲 16 处画面。后两条各生成一个新文件，已有文件不会被覆盖。

```bash
conda run -n una-film --no-capture-output python -B film/v2/rebuild.py verify
conda run -n una-film --no-capture-output python -B film/v2/rebuild.py check
conda run -n una-film --no-capture-output python -B film/v2/rebuild.py still --time 53.32 --out ~/Desktop/limes-frame.png
conda run -n una-film --no-capture-output python -B film/v2/rebuild.py all --out ~/Desktop/limes-rebuilt.mp4
```

本片在 Apple Silicon 的 macOS 上制作。重建使用 Apple Clang 21、CMake 3.28、FFmpeg 7.1（含 ffprobe、libx264、libx264rgb 和 AAC）、Python 3.11.15、NumPy 2.4.6、SciPy 1.17.1、Pillow 12.2.0。新机器可用下列命令准备独立环境，并将上方环境名换成 `limes-film`。

```bash
conda create -n limes-film -c conda-forge python=3.11 numpy=2.4.6 scipy=1.17.1 pillow=12.2.0
```

- 画面由本目录的 C++ 渲染器在 CPU 上生成，使用 macOS 的 libdispatch、系统字体 `/System/Library/Fonts/SFNS.ttf` 及 Blender 4.0.2 自带的 Embree 4。默认在 `/Applications/Blender.app/Contents/Resources/lib` 查找 `libembree4.dylib`。可将 `LIMES_EMBREE` 指向兼容的库目录，`LIMES_FONT` 指向字体文件。换字体后请检查排版。
- [重建入口](rebuild.py) 复制 [cpp](../../cpp/) 到系统临时目录，编译 [hg_film_export](../../cpp/src/hg_film_export.cpp) 并以 `heroes` 导出。只用其中两个场景。本次渲染所用源码为 `fe7330f266ddaae23aa46f1fdc9677488d970d37`。若算法已演进，可在单独目录解开该次提交的 `cpp/`，给 `check`、`still` 或 `all` 传入 `--cpp /path/to/cpp`。
- 全片会在临时目录生成约 8.2 GiB 无损分段，建议留出 12 GiB 空间。可用 `TMPDIR` 指定位置。正常退出时清理分段、编译文件、轨迹和未压缩音频。无需旧片、联网或下载额外模型。不同处理器、字体或编码器可能导致输出字节不同。
- `verify` 检查画幅、色彩、4,320 个显示时间戳、两条轨道时长和全片解码。本次交付文件为 92,369,653 字节，SHA-256 为 `1c525a5ebc5f3881dedbf0ed649b03fd6610e32dd824b6171abd1b71ffea7702`。

## 修改入口

| 工作 | 文件 |
| --- | --- |
| 时间线、快门、采样和编码 | [clockwork.py](src/clockwork.py) · [delivery.py](src/delivery.py) |
| 三维机体、镜头、光学材质和线稿 | [craft.py](src/craft.py) · [stage.py](src/stage.py) · [optics.cpp](src/optics.cpp) · [plate.hpp](src/plate.hpp) · [rays.hpp](src/rays.hpp) |
| 开场、环形密度、穿门和转场 | [engrave.py](src/engrave.py) · [fold.py](src/fold.py) · [passage.py](src/passage.py) · [bridge.py](src/bridge.py) |
| 预测球面、实际交会和片尾 | [cross.py](src/cross.py) · [fountain.py](src/fountain.py) · [close.py](src/close.py) · [jewel.py](src/jewel.py) · [letter.py](src/letter.py) |
| 原创配乐、单音、音效和混音 | [conductor.py](src/conductor.py) · [tune.py](src/tune.py) · [pit.py](src/pit.py) · [acoustics.py](src/acoustics.py) · [hall.py](src/hall.py) |

配乐为 36 小节，乐器分谱和动作音效由脚本合成。[音色索引](assets/orchestra.json) 记录 73 个单音的来源、起始采样和长度，音频去掉未用尾段后无损储存在 `assets/orchestra.flac`。录音来自 Sam Gossner 与 Simon Dalzell 的 [VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e)，Elan Hickler / Soundemote 参与采样剪辑。单音录音按 [CC0 1.0](https://github.com/sgossner/VSCO-2-CE/blob/440300901dfe9275fd84e0b7763af1f8443ae62e/LICENSE) 发布。
