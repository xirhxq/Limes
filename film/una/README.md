# Una

[本地分发版](../../outputs/film/una_1080p60.mp4) · 2 分 56 秒 · 1920 × 1080 · 60 fps · HEVC Main 10 · 立体声 · 无旁白

镜头从一只燕鸥的羽毛拉远。每一双翅膀都在自己的节拍上振动，整群鸟却像一次呼吸那样转向。如果 UAV 也能这样飞呢？

鸟群的尾迹在空中编成三条玻璃带，绕出片名，又收拢到一架 UAV 的旋翼上。随后，镜头把两个问题交给同一支机群。**场让每架 UAV 走向哪里？屏障怎样为下一步留出空间？** 最后，一颗被引导的光珠映出十四条交会航迹。镜头从虹膜里退出，回到开场的燕鸥。

Una 展示的是 Unified Field–Barrier Control。九组轨迹均由当前 [C++ 导出器](../../cpp/src/hg_film_export.cpp) 按 `N_sqrtConc_sat` 定稿重新生成，已取代 `fe7330f` 的旧数据。

本次只更新本地 **HEVC 分发版** `outputs/film/una_1080p60.mp4`。历史 H.264 母版 `Una.mp4` 未更新。Una 成片不纳入 Git，可在本地从源码重建。

## 九段仿真怎样读

左列是影片时间，右列除标明“片中”的位置外，时刻和时长均为仿真时间。连续变阵的四个阶段来自同一组 18 机轨迹。独立场景之间以运动和构图衔接，机号与时钟各自起算。

| 片中秒数 | 画面线索 | 画面中的数据 |
| --- | --- | --- |
| 0–32 | 燕鸥、片名、旋翼和隆起的蓝色环面 | 片头为造型动画。旋翼扫出的圆展开为目标密度的截面，最终主半径 3.30 米，分布宽度 σ 为 0.52 米。 |
| 32–50 | 单环、反向旋转的双环、均匀覆盖和移动环 | `grand_choreography`。18 架 UAV 连续飞行 28 秒。片中 39.2 秒可看双环全景，49.13 秒可看移动环末态。环心取自 `target`，倾角按原仿真时钟变化。 |
| 50–60 | 玻璃柱间的起伏地形 | `ergodic_search`。12 架 UAV，20 秒。`rb_xy` 的 63 张切片沿高度取最大值后各自归一化，地形起伏表示访问记忆的强弱。 |
| 60–70 | 痕迹逐渐淡去，三个站点随访问亮起 | `persistent_patrol`。5 架 UAV，36 秒。76 张记忆切片驱动地形，站点的明暗和提示音取自 451 组 `site_glow` 读数。 |
| 70–84 | 探测波扫过，玻璃墙逐渐显现 | `unknown_maze`。12 架 UAV，取 26 秒中的前 19.37 秒。仿真时钟启动前，初始已知的 218 个体素依次点亮。其余体素按 `voxels` 记录的发现时刻显现。 |
| 84–98 | 跟随 3 号机穿过窄门 | `narrow_passage`。14 架 UAV，取 20 秒中的前 7.20 秒。三块玻璃障碍物围出 2.10 米宽的开口。流线来自 2.00 秒的场快照，机身后的彩带沿实际航迹绘制。 |
| 98–108 | 六架离队，八架加入 | `dropout_join`。18 秒内共用 22 个机号。`active` 在 5.52 秒和 11.04 秒记录到在队数从 14 变为 8，再变为 16。 |
| 108–134 | 放大两机间距，再拉回十四条交会航迹 | `crossing_14`。片中约 118.72 秒可看制动假设，124.67 秒可看受控轨迹的最近间距。对应的仿真时刻分别为 1.64 秒和 2.80 秒。 |
| 134–145 | 青色机群搜索，金色机群跟踪目标 | `heterogeneous_dual`。同一次 22 秒仿真中，8 架 UAV 覆盖空间，6 架 UAV 跟踪移动环。分组取自 `group_ids`。 |
| 145–156 | 六架 UAV 将十颗光珠引向目标球 | `herding_3d`。26 秒内光珠位置来自 `sheep`。镜头跟随球内的 4 号光珠进入虹膜。 |
| 156–176 | 虹膜、鸟群和玻璃片标 | 眼睛里的倒影沿用十四机交会航迹。三条玻璃带在片尾重新合成字母 U。 |

无人机位置和速度用三次 Hermite 插值，光珠用分段三次保形插值。机体大小、场的厚度、记忆地形高度和轨迹线宽按画面缩放。鸟群、相机、机体姿态、光学材质及场景间过渡由动画脚本生成。

## 定稿轨迹的复核结果

机号和光珠编号均从 0 开始。[过门计数](../../cpp/include/hg/runner.hpp)按机体中心越过指定平面统计。环线偏差是机体中心到三维圆周的最短距离，0.48 米参考带取自[场景定义](../../cpp/include/hg/scenarios.hpp)中的目标密度宽度。交会每 0.04 秒导出一次，其余场景每 0.08 秒一次。下表的最小中心距取自各场景完整导出，单位为米，斜线右侧为该场景的 `d_safe`。这些数值只描述本次仿真采样，不能外推为实飞表现或连续时间保证。

| 场景 | 核对结果 | 最小中心距 / 阈值 |
| --- | --- | ---: |
| 连续变阵 | 13.20 秒时按最近环分为 **9+9**，18/18 均在参考带内，最大偏差 0.0779 m。28.00 秒时移动环参考带内有 **16/18** 架，13、16 号在带外，最大偏差 0.6316 m。 | 0.7096 / 0.65 |
| 遍历搜索 | 12 架机的航迹和访问记忆同步更新，最后一张切片在 19.84 秒。 | 0.6872 / 0.68 |
| 持续巡逻 | 三个站点分别按本次访问记录触发亮度变化，最后一张切片在 36.00 秒。 | 0.7126 / 0.68 |
| 未知迷宫 | 4 号机在 9.28 秒越过第二道墙（`x > 2.30 m`），3 号机在 10.32 秒最后通过（片中约 80.52 秒）。镜头截点前的最后一帧采样为 19.36 秒，此时及 26.00 秒均为 **12/12**。 | 0.6020 / 0.58 |
| 窄门 | 0、6 号机分别在 3.92、4.00 秒过门（`x > 0.50 m`）。4.00 秒首次全员通过（片中约 96.17 秒），7.20 秒时仍为 **14/14**。 | 0.6076 / 0.60 |
| 离队与重组 | 16–18 秒内，16 架在队 UAV 的最大环线偏差为 0.0723 m。 | 0.8229 / 0.65 |
| 十四机交会 | 相对各自对径目标，沿外向半径的最大正向超调为 **0.0097 m**。16.00 秒时平均三维位置误差为 0.0096 m。 | 0.7251 / 0.72 |
| 异构分工 | 8 机搜索组与 6 机跟踪组共享空域。22.00 秒时跟踪组到目标环线的平均距离为 0.5564 m。 | 0.6656 / 0.66 |
| 集群引导 | 26.00 秒时半径 1.70 米的目标球内有 **7/10** 颗光珠（旧版 9/10），5、7、9 号在球外。右列只统计六架 UAV。 | 0.9500 / 0.62 |

- **移动环**采用 `0.65_smooth`。从 20.50 秒开始，环心沿原路径平滑起步，1.5 秒内以 C¹ 连续的速度曲线达到原速的 0.65 倍。`smooth_moving_ring = false` 对应原速压力测试，本片使用默认的 `true`。与旧版比较时，须同时考虑控制律和目标运动的变化。
- **迷宫**共有 616 个互异占用体素，初始 218 个，其余 398 个在 0.08–7.16 秒首次发现。相同位置的体素中，有 12 个的首次发现时间与旧版不同。计入零时刻，发现批次从 135 增至 138。迷宫导出不含 `min_pair_global` 和 `d_safe`，表中距离由逐帧位置重算，阈值取自 `make_maze_3d`。其余场景使用导出器舍入坐标前计算的 `min_pair_global`。

交会与异构分工在镜头末端已开始向下一场过渡，引导段的目标球也在虹膜特写前淡出。表中的终点误差和入球数按完整 JSON 的末帧统计。

### 两架 UAV 之间的三个读数

- **0.693 m** 是 5、6 号 UAV 的制动预测。以仿真 1.64 秒的导出状态为起点，先按当前速度前进一个控制步长 0.04 秒，再各以 3.2 m/s² 制动。13 个同步时刻的最小预测中心距为 `gap0 = 0.692537 m`。见[制动曲线](../../cpp/include/hg/stop_curve.hpp)和[画面采样](src/cross.py)。
- **0.720 m** 是交会的名义中心距阈值 `d_safe`，两个球各取其一半作为半径。此场景另有 0.00512 米的离散步长补偿。
- **0.725 m** 是受控轨迹中的全队最小采样中心距。`gap1 = min_pair_global = 0.725120 m`，`closest_rec_idx = 70`，对应仿真 2.80 秒。此时 5、6 号机的间距按毫米显示也为 0.725 米。导出的坐标只保留四位小数，重新排序可能改变最小值出现的时刻和机对。

## 复核和重建

从仓库根目录运行。`verify` 可直接检查已有成片。`check` 从当前 `cpp/` 导出九组数据，核对轨迹、镜头时钟和音色库，再试渲 57 处代表画面。`still` 输出单帧。最后两行重建并验证与本次交付相同规格的分发版。新输出路径必须尚不存在。

```bash
conda run -n una-film --no-capture-output python -B film/una/rebuild.py verify
conda run -n una-film --no-capture-output python -B film/una/rebuild.py check
conda run -n una-film --no-capture-output python -B film/una/rebuild.py still --time 173.4 --out film/una/.refresh/Una.png
conda run -n una-film --no-capture-output python -B film/una/rebuild.py all --compact --out film/una/.refresh/una_1080p60.mp4
conda run -n una-film --no-capture-output python -B film/una/rebuild.py verify film/una/.refresh/una_1080p60.mp4
```

- 制作环境为 Apple Silicon 上的 macOS、Apple Clang 21、CMake 3.28.3、FFmpeg 7.1（含 ffprobe、libx264、libx264rgb、libx265 和 AAC）、Python 3.11.15、NumPy 2.4.6、SciPy 1.17.1、Pillow 12.2.0。可用 `conda create -n una-film -c conda-forge python=3.11 numpy=2.4.6 scipy=1.17.1 pillow=12.2.0` 创建 Python 环境。
- 本片使用 macOS 的 libdispatch 和系统字体 `/System/Library/Fonts/SFNS.ttf`。CPU 渲染器默认从 `/Applications/Blender.app/Contents/Resources/lib` 加载 Blender 4.0.2 附带的 `libembree4.dylib`。可用 `UNA_EMBREE` 指定兼容库所在目录，`UNA_FONT` 指定字体文件。替换字体后请复核排版。
- [重建脚本](rebuild.py) 在临时目录编译 [C++ 源码](../../cpp/) 的副本，使用 `Release` 和 `UNA_ENABLE_NATIVE_OPT=OFF`，执行 `hg_film_export` 的 `all` 模式。脚本逐项报告九组 JSON 的 SHA-256 与 `REFERENCE` 是否一致。指纹差异会提示复核，`flight_check()` 中的读数或时钟校验失败会中止构建。需要指定另一份同版本源码时，可向 `check`、`still` 或 `all` 传入 `--cpp /path/to/cpp`。处理器、字体、库和编解码器版本可能影响重建结果。
- 复建需保留本目录、`cpp/` 和[共用音色库](../v2/assets/)。运行时无需旧成片或联网。全片分为 88 个两秒的 RGB 片段，建议临时盘预留 12 GiB，可用 `TMPDIR` 指定位置。脚本正常退出时清理编译目录、轨迹、分段、未压缩音轨和编码日志。`--out` 指定的文件会保留。
- `all --compact` 生成双遍编码的 HEVC Main 10 分发版。要另行生成 H.264 高清母版，可用 `all --out <新母版路径.mp4>`，并可加 `--compact-out <新分发版路径.mp4>` 共用一次渲染。两种编码均采用 Rec.709 和 48 kHz 双声道 AAC。`verify` 检查画幅、颜色、10,560 个显示时间戳和音画时长，并完整解码音视频。

| 本次分发文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| [本地 HEVC 分发版](../../outputs/film/una_1080p60.mp4) | 97,149,662 | `e10a79931891092c98e7aa693c4f6f57f959cad88f2787e0ce34f8e64e46d5da` |

## 修改入口

| 想改的内容 | 从这里开始 |
| --- | --- |
| 镜头时钟、采样和编码 | [timeline.py](src/timeline.py) · [delivery.py](src/delivery.py) |
| 机体、相机、线稿和光学渲染 | [craft.py](src/craft.py) · [stage.py](src/stage.py) · [optics.cpp](src/optics.cpp) · [letter.py](src/letter.py) |
| 燕鸥、鸟群、片名与起飞 | [tern.py](src/tern.py) · [air.py](src/air.py) · [signature.py](src/signature.py) · [takeoff.py](src/takeoff.py) |
| 变阵、记忆、迷宫、窄门和增减员 | [grand.py](src/grand.py) · [memory.py](src/memory.py) · [discover.py](src/discover.py) · [passage.py](src/passage.py) · [reunion.py](src/reunion.py) |
| 制动、交会、分工和引导 | [cross.py](src/cross.py) · [fountain.py](src/fountain.py) · [ensemble.py](src/ensemble.py) · [nocturne.py](src/nocturne.py) |
| 虹膜、回归鸟群与 U 形片标 | [iris.py](src/iris.py) · [return_home.py](src/return_home.py) · [south.py](src/south.py) · [emblem.py](src/emblem.py) |
| 总谱、独奏、事件音效和混音 | [conductor.py](src/conductor.py) · [solo.py](src/solo.py) · [pit.py](src/pit.py) · [acoustics.py](src/acoustics.py) · [hall.py](src/hall.py) |

配乐共 88 小节。开篇的四音主题在鸟群回归时重现，交会段沿用并调整了 Limes 第二版的音乐材料。站点变化、体素发现和队伍增减的声音按仿真事件安排。[单音索引](../v2/assets/orchestra.json) 和 `orchestra.flac` 共保存 73 个单音，来自 Sam Gossner 与 Simon Dalzell 的 [VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e)。Elan Hickler / Soundemote 参与采样剪辑。单音录音采用 [CC0 1.0](https://github.com/sgossner/VSCO-2-CE/blob/440300901dfe9275fd84e0b7763af1f8443ae62e/LICENSE)。
