# Warp 浸入边界与可微流固耦合

[安装与运行](../README.md#build) · [算例环境](../README.md#gpu-recipes) · [自定义边界定律](../docs/domain_modules/ibm.rst) · [接口源码](../warp/ibm.py) · [基准测试](../warp/examples/benchmarks/IBM.md)

在仓库根目录启动 JupyterLab，进入 `recipes/`。每个 Notebook 都可单独从头运行，默认使用 `cuda:0`。图片保存在 `assets/`，命令行示例位于 [warp/examples/ibm](../warp/examples/ibm)。

02 至 05、09 至 14 使用 CuPy FFT。02、04、05 需要多组长时间仿真。02 最后一节额外运行七组工况，可单独预留时间。双翼对照同时保留两组临时快照，建议至少预留 600 MiB。单独下载 Notebook 时请保留同级的 `assets/` 目录。

## 动态案例

点击预览进入对应 Notebook。[算例与验收](#算例与验收)列出了每项计算要回答的问题。静态原理图保留在各自的 Notebook 中。

| 流场与边界 | 运动与优化 |
|:---:|:---:|
| [<img src="assets/animations/01.gif" width="430" alt="标记点与网格传递">](01_marker_transfer_and_gain_gradient.ipynb)<br>[01 · 标记点与网格传递](01_marker_transfer_and_gain_gradient.ipynb) | [<img src="assets/animations/06.gif" width="430" alt="等面积截面优化">](06_ellipse_vibration_shape_optimization.ipynb)<br>[06 · 等面积截面优化](06_ellipse_vibration_shape_optimization.ipynb) |
| [<img src="assets/animations/02.gif" width="430" alt="圆柱尾流与升力">](02_cylinder_drag_and_vortex_shedding.ipynb)<br>[02 · 圆柱尾流与升力](02_cylinder_drag_and_vortex_shedding.ipynb) | [<img src="assets/animations/04.gif" width="430" alt="圆柱振动与尾流">](04_cylinder_vibration_and_wake_frequency.ipynb)<br>[04 · 圆柱振动与尾流](04_cylinder_vibration_and_wake_frequency.ipynb) |
| [<img src="assets/animations/03.gif" width="430" alt="翼型俯仰与升沉">](03_naca0018_pitch_heave_and_loads.ipynb)<br>[03 · 翼型俯仰与升沉](03_naca0018_pitch_heave_and_loads.ipynb) | [<img src="assets/animations/07.gif" width="430" alt="圆盘减振控制">](07_disk_force_and_torque_control.ipynb)<br>[07 · 圆盘减振控制](07_disk_force_and_torque_control.ipynb) |
| [<img src="assets/tandem.gif" width="430" alt="双翼尾迹干涉">](05_tandem_foil_phase_and_wake_interference.ipynb)<br>[05 · 双翼尾迹干涉](05_tandem_foil_phase_and_wake_interference.ipynb) | [<img src="assets/animations/08.gif" width="430" alt="参数反演收敛">](08_identify_stiffness_viscosity_and_inflow.ipynb)<br>[08 · 参数反演收敛](08_identify_stiffness_viscosity_and_inflow.ipynb) |
| [<img src="assets/animations/09.gif" width="430" alt="实心与开缝屏障">](09_vortex_impact_on_slotted_screen.ipynb)<br>[09 · 实心与开缝屏障](09_vortex_impact_on_slotted_screen.ipynb) | [<img src="assets/animations/10.gif" width="430" alt="光壁与带挡板搅拌槽">](10_baffled_tank_rotor_work_and_swirl.ipynb)<br>[10 · 光壁与带挡板搅拌槽](10_baffled_tank_rotor_work_and_swirl.ipynb) |
| [<img src="assets/animations/11.gif" width="430" alt="圆环截面与修正次数">](11_tilted_torus_surface_leakage.ipynb)<br>[11 · 圆环截面与修正次数](11_tilted_torus_surface_leakage.ipynb) | [<img src="assets/animations/12.gif" width="430" alt="球体正转与反转">](12_spinning_sphere_speed_inference.ipynb)<br>[12 · 球体正转与反转](12_spinning_sphere_speed_inference.ipynb) |
| [<img src="assets/animations/13.gif" width="430" alt="转子自由降速">](13_free_rotor_inertia_design.ipynb)<br>[13 · 转子自由降速](13_free_rotor_inertia_design.ipynb) | [<img src="assets/animations/14.gif" width="430" alt="弹性支撑设计复核">](14_cylinder_support_design_and_validation.ipynb)<br>[14 · 弹性支撑设计复核](14_cylinder_support_design_and_validation.ipynb) |

## 复现动画

在仓库根目录完成 [CUDA 安装](../README.md#build)后运行。每个编号单独生成，输出会覆盖同名预览。05 复用原有双翼渲染器和首页头图。14 读取三组长时轨迹，已有结果可跳过求解。

```bash
uv pip install matplotlib pillow
python -m recipes.render_gallery 9 10
# Other previews, including the eight-cycle tandem simulation
python -m recipes.render_gallery 1 2 3 4 5 6 7 8 11 12 13
# Generate these trajectories once in a fresh directory
python -m warp.examples.ibm.example_support --validate runs/support
python -m recipes.render_gallery 14 --support runs/support
```

- 01 是标记位置扫描。06 和 08 按实际优化迭代播放。其余动画按求解时间抽样。循环播放会返回起点，播放速度不代表实际求解速度。
- 02 和 04 选取最后 12 个对流时间，黄点分别标记升力系数和横向位移。03 和 05 分别展示第四和第八周期。09 至 12 左右同步，色标固定。11 和 12 展示三维计算的中平面切片。
- 14 对比最后 60 个对流时间内的位移。减振最强的方案未通过周期检查，详见[验收结果](../warp/examples/benchmarks/IBM.md#spring-mounted-cylinder)。

[渲染脚本](render_gallery.py)使用模拟状态、诊断时序和优化历史。无需额外下载流场文件。

## 算例与验收

在仓库根目录激活已安装 GPU 和 Notebook 依赖的环境后，可按顺序执行全部默认单元。每份 Notebook 使用独立内核。遇到异常时命令停止，结果不会写回原文件。14 的长时间验证需单独启用 `run_long`。

```bash
python -m jupyter nbconvert --execute --to notebook --stdout --ExecutePreprocessor.timeout=-1 recipes/*.ipynb >/dev/null
```

研究非定常流场可从 09 或 10 开始。09 考察初始涡对与静止屏障的相互作用，10 考察受限空间内运动叶片与固定挡板的相互作用。这两例使用双向周期网格和给定壁面速度，只做正向计算。研究双向流固耦合可从 04 开始，可微优化和反演见 06 至 08。

| 算例 | 要回答的问题 | 核验方法 |
|---|---|---|
| [01 标记点传递与壁面增益梯度](01_marker_transfer_and_gain_gradient.ipynb) | 如何自定义移动多孔屏的阻力定律？ | 比较三种传递核的离散功和插值误差，用解析解与中心差分核对冲量对屏速的导数 |
| [02 圆柱阻力与脱涡频率](02_cylinder_drag_and_vortex_shedding.ipynb) | 能否同时预测载荷和脱涡频率？ | Re = 100，分别改变网格与时间步，对比文献中的阻力、升力幅值及 St |
| [03 振荡翼型的相位载荷](03_naca0018_pitch_heave_and_loads.ipynb) | 俯仰与升沉怎样影响瞬时反力？ | 四分之一弦长处转动，差分检查壁面速度，分解法向和切向滑移 |
| [04 弹性支承圆柱的振动与尾流同步](04_cylinder_vibration_and_wake_frequency.ipynb) | 结构与尾流何时表现出频率同步？ | 对比约化速度 4、6、8 下的位移、尾流和干态固有频率 |
| [05 双翼相位差与尾流干涉](05_tandem_foil_phase_and_wake_interference.ipynb) | 相位差怎样改变两翼受力？ | 同一间距下对比同相与滞后 90°，按各自运动相位对齐 |
| [06 等面积椭圆的减振形状优化](06_ellipse_vibration_shape_optimization.ipynb) | 改变截面形状能否减小振动？ | 中心差分复核约束梯度，对比 24、32、48 个标记点 |
| [07 圆盘平移和旋转的联合控制](07_disk_force_and_torque_control.ipynb) | 横向力和力矩能否抑制圆盘运动？ | 零增益解析解、修正次数、梯度及时间步敏感性 |
| [08 流场与位移联合反演刚度、黏度和来流](08_identify_stiffness_viscosity_and_inflow.ipynb) | 流场与位移观测能否识别三个参数？ | 完整与分段反传对照，再加入 1% 合成噪声 |
| [09 涡对撞击开缝屏障](09_vortex_impact_on_slotted_screen.ipynb) | 开缝如何改变屏障冲量与下游涡量？ | 对比自由演化、实心和开缝屏障，核对动量收支与修正次数 |
| [10 带挡板搅拌槽启动](10_baffled_tank_rotor_work_and_swirl.ipynb) | 挡板怎样改变驱动功与流体旋转？ | 核对力矩和壁面功率，比较第二圈环带平均转速 |
| [11 三维倾斜圆环的表面穿透](11_tilted_torus_surface_leakage.ipynb) | 速度场散度接近零，壁面是否仍会漏流？ | 在 6,144 个点测量法向速度，比较修正次数和三档网格 |
| [12 旋转球体的转速反演](12_spinning_sphere_speed_inference.ipynb) | 从球体外部流速能否反推壁面转速？ | 反转对称性、三档中心差分、合成观测偏移 1% 后的反演 |
| [13 固定轴球形转子的自由降速与惯量设计](13_free_rotor_inertia_design.ipynb) | 流体反力矩如何影响降速？达到目标转速需要多大惯量？ | 核对角冲量与能量、中心差分和 96³ 网格复算 |
| [14 弹性支撑圆柱的刚度与阻尼设计](14_cylinder_support_design_and_validation.ipynb) | 启动阶段的减振收益能否维持？ | 反向传播、单边差分和两个长时窗口的周期检查 |

11 和 12 用三维周期立方体内的交错网格，分别给定静止和旋转壁面。两例共用 `wp.ibm.penalize_mac3d`，在每个速度面按有符号距离施加修正。算例 11 的来流为初值，未持续驱动。算例 12 的转速由外部指定，未求解结构动力学。

13 释放绕固定轴的转动自由度，流体与球体双向交换角冲量。计算域内保留球内流体，结构项只计高于排开流体的转动惯量。目标是给定时刻保留 50% 初速。在 32³ 和 48³ 上分别设计，转至 96³ 复算后保留 51.35% 和 50.59%。这个差异反映离散误差，尚未验证真实阻力矩。

14 使用 512² 网格和八次变权修正。默认运行优化和梯度检查，最后一节可选三组长时计算。优化点的后期位移均方值更小，但未通过周期检查。邻近刚度方案通过检查，后期位移均方值比基准降低 29.2%。[复算命令和判据](../warp/examples/benchmarks/IBM.md#spring-mounted-cylinder)使用同一套离散参数。

## 精度与验证边界

下面的误差来自 GB10、FP64、CUDA 上的[解析解测试](../warp/tests/test_ibm.py)。前两项不含固体，用于分离流体离散误差。后两项将网格内的流体速度与非定常平板剪切流解析解比较。测试阈值用于发现实现退化，工程验收仍需按目标物理量另定误差限。

| 算例 | 分辨率（由粗到细） | 速度误差（同序） |
|---|---|---|
| 二维 Taylor–Green 涡 | 每边 16、32、64 格 | 0.02222%、0.00519%、0.00128% |
| 三维平移剪切波 | 每边 16、32、64、96 格 | 5.017%、1.244%、0.310%、0.138% |
| 二维启动 Couette 流，三次插值，4 次修正 | 间隙 8、12、16、24 格 | 3.57%、2.25%、1.64%、1.06% |
| 三维启动 Couette 流，SDF，1 次修正 | 间隙 8、12、16、24 格 | 0.90%、0.66%、0.52%、0.36% |

- Taylor–Green 涡按速度场相对 L² 误差计，速度幅值随时间按 exp(−2νk²t) 衰减。该流动的对流项可以由压力平衡，对一般对流精度的约束较弱。
- 三维剪切波在均匀流中平移四分之一个箱长，UL/ν = 40。按横向速度相对 L² 误差计。解析解为 U sin(k(x−Ut)) exp(−νk²t)，k = 2π/L。单元测试同时核对中心通量的离散放大因子。网格加密时，时间步随物理网格宽度的平方缩小。该算例的近二阶收敛不意味着时间积分具有二阶精度。
- Couette 流的间隙为 H，壁速为 U，UH/ν = 4，νt/H² = 1/8。对切向速度沿壁面取平均，报告间隙内剖面相对解析解的均方根偏差除以 U。两种方法的掩膜、计算域和修正次数不同，不能直接按表中误差排名。这里没有验证曲面压力、力矩或双向耦合的物理精度。

三维示例采用中心动量通量和显式 Euler 时间步。格子单位下，常速周期输运的线性稳定条件为 |U|² ≤ 2ν 且 6ν ≤ 1。变速流和壁面附近仍需检查局部速度和时间步。此格式不适合无黏输运。

与 [4636cde](https://github.com/jkrescue/WarpFSI/commit/4636cde) 的迎风格式相比，64³ 剪切波误差从 7.18% 降至 0.31%。同网格的倾斜圆环每步修正三次，第 128 步法向穿透速度 RMS/U 从 0.860% 增至 0.878%，第 1024 步从 0.496% 增至 0.545%。降低输运耗散未能同步改善壁面约束。

`python -m unittest warp.tests.test_ibm -k moving_boundary_balance` 在周期域内检查自由运动圆形透水边界。保持阻力系数和积分时长不变，分别用 8、16、32 步推进，检查速度场相邻加密差异是否缩小、离散散度与流固总动量误差是否接近零，并用中心差分核对末端位移对边界初始横坐标的导数。该测试不验证无滑移刚体的阻力系数。

在仓库根目录安装 GPU 算例依赖后，可复算全部网格。单元测试只选较小网格。

```python
import warp as wp
from warp.tests.test_ibm import couette_error, taylor_green_error, wave_error

with wp.ScopedDevice("cuda:0"):
    print("Taylor-Green", [taylor_green_error(n) for n in (16, 32, 64)])
    print("Shear wave", [wave_error(n) for n in (16, 32, 64, 96)])
    for volume in (False, True):
        print("Couette", volume, [couette_error(h, volume) for h in (8, 12, 16, 24)])
```

## 计算约定

二维标记点算例的速度数组按 `(2, nx, ny)` 排列，标记点位置、目标速度和冲量按 `(点数, 2)` 排列。计算使用双精度。两个速度分量相对单元左下角的偏移分别为 (0, ½) 和 (½, 0)。流体在 y 方向周期延拓，x 方向可选入口与出口或周期边界。无论采用哪种流体边界，标记点在 x 方向均要求插值模板完整。超界时采样返回 NaN，冲量分配跳过对应分量并写入无效标志。

用 `gather, spread = wp.ibm.get_transfer_kernels("peskin4")` 获取配对的插值与回传核。可选 `linear`、`catmull_rom` 和 `peskin4`。先用 `gather` 采样流速，再用 `compute_direct_forcing` 或自定义 `@wp.kernel` 计算作用于流体的冲量，最后用 `spread` 累加到已清零的网格增量。插值和回传在普通数组内积下互为转置。用户需按模型处理弧长权重、质量与时间步折算。案例 01 展示了如何固定传递核、替换施力定律，并验证屏速梯度。

`advance_coupled` 使用单位网格间距，先预测结构状态并投影流速。每次迭代只投影新增的网格冲量，再累加到流场，并将原冲量的反作用施加给结构。入口模式下，即使 IBM 强制系数为零，重复投影整个速度场也会改变出口流动。结构状态每行保存一个自由度的位移和速度，可描述横向平移、双向平移或圆盘平移加转动。任意水翼的规定位姿由 `transform_rigid_markers` 计算。结构模型限于集中参数，未覆盖连续柔性体。

[单元测试](../warp/tests/test_ibm.py) 的形状梯度检查覆盖两个半轴、质量、阻尼、刚度、黏度和入口速度。检查点重算要求每步写入新的状态数组，保留所有共享参数，并在同一流上执行正反向计算。

## 算例解读

**涡对撞击屏障**中，取向右为正。第 1200 步，实心屏障累计水平冲量为 +107.8，开缝后为 −189.8。每步修正从 4 次增至 8 次后，开缝结果为 −191.8。下游窗口内涡量平方积分与初始全域值之比为 0.158，包含缝口产生的次生涡，不能解释为原有涡对的透过率。

**带挡板搅拌槽**中，四叶桨从静止瞬时启动。以转轴角速度归一化，第二圈测量环带的平均角速度由 0.3000 降至 0.2719，两圈累计驱动功由 170.66 增至 171.74。每步修正次数从 4 增至 8 后，平均角速度降幅从 9.37% 变为 9.57%，驱动功增幅从 0.63% 变为 0.65%。这里评价的是整体旋转和驱动需求，混合均匀性还需要浓度场验证。

**固定圆柱**采用 16 格直径的基准网格。平均阻力系数 1.630、升力半峰峰值 0.428、尾流 St 0.1775，相对[文献表 2 中 Liu 等人的数值结果](https://arxiv.org/pdf/1812.06840#page=30)分别偏高 20.8%、26.2%、8.2%。时间步减半后平均阻力系数仍为 1.616。使用三次插值并保持每直径 16 格，计算域边长从 16D 扩大到 32D 后，平均阻力系数从 1.594 降至 1.464。32D 域内加密至每直径 20 格，阻力、升力幅值及 St 仍分别高约 8.1%、8.6%、3.9%。计算域和边界条件与参考算例存在差异，尚不能据此认定载荷精度达标。

**涡激振动**采用干质量比 10，按干质量确定刚度和阻尼。参照 [Uhlmann 式 (13a)](https://arxiv.org/pdf/1809.08170#page=7)，平动方程采用扣除排开流体后的质量比 9。升力估计等于网格反力加排开流体质量乘结构加速度。末步用控制体横向动量独立核对网格反力。该校核无法验证无穿透假设。

约化速度为 4、6、8 时，后半段位移半峰峰值与直径之比分别为 0.031、0.370、0.043。约化速度 6 时，结构与尾流的无量纲频率均约为 0.166。每步修正由 4 次增至 8 次，滑移 RMS/U 从 1.09% 降至 0.54%，振幅比从 0.370 变为 0.385。结果对迭代次数和时间窗敏感，尚未确认稳态振幅或锁频区间。

**振荡翼型与串列双翼**采用规定运动。对齐局部运动相位后，同相与滞后 90° 两种工况的竖向反力系数差值均方根，前翼约 0.187，后翼约 3.375。这里的反力包含内部虚拟流体惯性，不能直接解释为外部水动力。

**形状优化与反演**分别检查离散化和观测误差。边界标记点数从 24 变到 48，形状优化收益均约 10%。算例 08 只读取下游 160 个速度分量和两个位移，排除直接指定的入口。初始流速 0.10，入口真值 0.11。预算为 24 次迭代，分别按各观测数组均方根的 1% 添加噪声。黏度相对误差依次为 +23.82%、+46.80%、−34.66%。无噪声拟合成功仍不足以证明参数在有噪声时可可靠辨识。三组样本不足以估计置信区间。

**主动减振**算例以零增益隔离结构响应，用阻尼振子解析解校核平移和转动。恢复耦合后，通过离散动量平衡计算反力和反力矩。首步滑移降低时，力矩仍随迭代次数变化，载荷收敛需单独检验。

采用每步 24 次修正，96 步内横向位移、转角对应的弧长和控制输入的加权平方积分从 3.263 降至 2.131。保持物理时长和控制输入不变，时间步减半后降幅由 34.69% 变为 34.16%。这个时段内来流仅行进 0.6 个直径，结果适用于启动瞬态。

## 逐次修正系数

`wp.ibm.advance_coupled` 的一维 `gain` 在各次修正中复用。二维数组的每行对应一次修正，形状为 `(iters, 1)`。纯平移还可用 `(iters, marker_count)` 为各标记点分别指定系数。每行给出含弧长权重的完整系数。对系数求导时，传入开启梯度的 Warp 数组。分段重算时将它列入 `parameters`。

[圆柱算例](../warp/examples/ibm/example_cylinder.py) 的 `relaxation` 传入的是相对基准系数的乘数。下例采用 Chebyshev 节点的倒数。试验区间 [0.05, 1.55] 未经谱界认证。若网格、标记间距、几何或结构参数改变，应重新检查稳定性。默认仍使用等权修正。

~~python
import numpy as np
from warp.examples.ibm.example_cylinder import simulate

k = 8
weights = 1 / (0.8 + 0.75 * np.cos(np.pi * (np.arange(k) + 0.5) / k))
for factors in (None, weights):
    h, *_ = simulate(
        "cuda:0", diameter=16, domain=16, cubic=True, reduced_velocity=6,
        duration=360, corrections=k, relaxation=factors,
    )
    t, _, cl, y, _, slip = h[:, h[0] > 300]
    print(np.ptp(y) / 2, np.ptp(cl) / 2, np.sqrt(np.mean(slip**2)))
~~

在 16D 域、时间步 1 下，末窗振幅比为 0.3915 和 0.3986，升力半峰峰值为 0.2060 和 0.2405，滑移 RMS/U 为 0.452% 和 0.154%。等权修正 32 次的对应结果为 0.3978、0.2350 和 0.086%。位移接近不能证明载荷收敛。

将计算域扩至 32D，保持每直径 16 格、三次插值、时间步 1 和末窗 300 < tU/D ≤ 360。固定圆柱取 `reduced_velocity=None`，移动圆柱取 6。各次修正采用相同系数或按上式重新计算 k 个权重。

| 修正方案 | 固定 Cd 均值 | 振动 A/D | 振动 Cl 幅值 | 振动滑移 |
|---|---:|---:|---:|---:|
| 8 次等权 | 1.4522 | 0.4119 | 0.2695 | 0.441% |
| 8 次变权 | 1.4393 | 0.4195 | 0.3015 | 0.148% |
| 16 次变权 | 1.4382 | 0.4196 | 0.3056 | 0.048% |
| 32 次等权 | 1.4404 | 0.4187 | 0.2996 | 0.083% |

8 次变权与 32 次等权的振幅比相差约 0.21%，升力幅值相差约 0.64%。16 次变权的升力幅值仍比 32 次等权高约 2.0%。这些差异衡量迭代敏感性，不能替代外部验证。

**GB10 计时**　使用 [fccbad9](https://github.com/jkrescue/WarpFSI/commit/fccbad9) 的振动圆柱示例，Ur = 6，32D 域，512² 网格，三次插值，FP64，时间步 1。每种配置预热 64 步。六轮分别使用三种方案的六种排列，每次从相同初始状态计算 1024 步（`duration=6.4`）。用 `time.perf_counter()` 和前后设备同步计整次 `simulate` 调用，包含分配、采样、主机传输和末步动量校核。其余 IBM 作业已结束，另有常驻 GPU 进程，设备未独占。

| 修正方案 | 中位耗时（毫秒/步） | 第 25–75 百分位 |
|---|---:|---:|
| 8 次等权 | 8.254 | 8.247–8.255 |
| 8 次变权 | 8.256 | 8.241–8.278 |
| 32 次等权 | 30.288 | 30.285–30.342 |

8 次变权相对 32 次等权的逐轮耗时比中位数为 3.67 倍。相同修正次数下两种权重耗时相近。收益来自减少修正次数。计时覆盖启动阶段，载荷对照来自独立的长时计算，未测反向传播加速比。

## 圆柱长时对照

[算例 02](02_cylinder_drag_and_vortex_shedding.ipynb) 和 [算例 04](04_cylinder_vibration_and_wake_frequency.ipynb) 的默认时长为 120。将其延长至 360，在 16D 域内沿用线性插值、每直径 16 格、每步修正 4 次时，约化速度 6 的振幅比从第二个 60 单位时间窗的 0.370 增至最后一个窗口的 0.389。约化速度 8 时则从 0.043 降到 0.031。

下表改用 32D 方域、三次插值和配对回传。每行分别运行固定圆柱和约化速度 6 的振动圆柱。Re = 100，来流速度 0.1，干质量比 10，阻尼比 0.01。此表保留增量投影改动前的基线。复算时请切换至 [cc2f7cb](https://github.com/jkrescue/WarpFSI/commit/cc2f7cb)，使用 GB10 和 FP64。统计区间为 300 < tU/D ≤ 360，共 1200 个样本。升力系数和位移取半峰峰值，滑移为振动圆柱标记点速度误差的均方根除以来流速度。

| 每直径格数 | 格子时间步 | 修正次数 | 固定 Cd 均值 | 固定 Cl 幅值 | 振动 A/D | 振动 Cl 幅值 | 振动滑移 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 4 | 1.4653 | 0.3737 | 0.4019 | 0.2317 | 0.986% |
| 16 | 1 | 8 | 1.4523 | 0.3768 | 0.4117 | 0.2693 | 0.441% |
| 16 | 0.5 | 4 | 1.4515 | 0.3719 | 0.4090 | 0.2734 | 0.520% |
| 16 | 0.5 | 8 | 1.4435 | 0.3720 | 0.4133 | 0.2928 | 0.240% |
| 24 | 1.5 | 4 | 1.4611 | 0.3634 | 0.3845 | 0.1389 | 1.489% |
| 24 | 1.5 | 8 | 1.4424 | 0.3696 | 0.4021 | 0.1800 | 0.668% |
| 24 | 0.75 | 4 | 1.4416 | 0.3650 | 0.3990 | 0.1841 | 0.758% |
| 24 | 0.75 | 8 | 1.4316 | 0.3671 | 0.4081 | 0.2069 | 0.341% |
| 32 | 2 | 4 | 1.4677 | 0.3566 | 0.3679 | 0.1276 | 2.032% |
| 32 | 2 | 8 | 1.4432 | 0.3659 | 0.3950 | 0.1470 | 0.950% |
| 32 | 1 | 4 | 1.4429 | 0.3613 | 0.3920 | 0.1516 | 1.044% |
| 32 | 1 | 8 | 1.4296 | 0.3642 | 0.4056 | 0.1848 | 0.485% |

每直径 24 格、每步修正 4 次时，时间步从 1.5 减至 0.75，固定圆柱阻力均值变化约 1.3%，振动圆柱的升力幅值变化约 32.5%。使用较小的时间步再把修正次数翻倍，滑移减半，振动升力幅值仍增加约 12.4%。载荷尚未收敛。同一列时间步因子下，格子时间步随直径格数变化以保持每个对流时间内的步数不变，不能从这些数据外推纯空间收敛阶。

同一基线的约化速度扫描采用每步 4 次修正和格子时间步 D/16。表内为末窗 A/D。各点从静止支撑独立启动。

| 每直径格数 | Ur = 4 | 5 | 5.5 | 6 | 6.5 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.0231 | 0.4669 | 0.4442 | 0.4019 | 0.3422 | 0.0875 | 0.0344 |
| 24 | 0.0222 | 0.4498 | 0.4260 | 0.3845 | 0.3203 | 0.0677 | 0.0366 |
| 32 | 0.0217 | 0.4337 | 0.4100 | 0.3679 | 0.3059 | 0.0643 | 0.0388 |

三个网格的最大采样振幅均出现在 Ur = 5。采样间距和初始条件不足以定位连续峰值或判断滞回。

<details>
<summary>复算第一行，依次输出工况、平均阻力或振幅比、升力幅值和滑移比</summary>

~~python
import numpy as np
from warp.examples.ibm.example_cylinder import simulate

for ur in (None, 6):
    history, *_ = simulate(
        "cuda:0", diameter=16, domain=32, cubic=True, dt=1.0,
        corrections=4, reduced_velocity=ur, duration=360,
    )
    t, cd, cl, y, wake, slip = history[:, history[0] > 300]
    assert len(t) == 1200
    value = cd.mean() if ur is None else np.ptp(y) / 2
    print(ur, value, np.ptp(cl) / 2, np.sqrt(np.mean(slip**2)))
~~~

</details>

## 适用范围

双水翼使用规定运动，边界滑移和流场散度用于检查数值实现。联合反演的观测由同一离散模型生成。减振案例针对给定初扰动优化开环输入，未验证闭环稳定性。上述结果不能用于推断实验推力、效率、含噪反演精度或网格收敛性。用于实际设计前需独立评估网格和时间步敏感性、内部虚拟流体惯性及长时间梯度稳定性。
