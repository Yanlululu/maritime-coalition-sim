# Multi-USV 动态海洋观测与联盟调度底座

本工程把共享 SAC–Boids 连续控制与 HeteroMRTA 注意力调度接在同一物理仿真世界上。多艘双推进器无人艇对多个自主运动、主动避碰的观测目标形成持续环形观测联盟；目标确认完成后释放成员，成员从当时的位置、航向、纵荡、横荡和艏摇状态继续执行下一目标。调度层不预测或填入任务耗时，实际经过时间全部来自加载底层权重后的 3-DoF 闭环积分。

本项目独立于其他 ARBoids 研究分支。本次源码与成果以 GitHub 为持久交付端，训练在远端计算目录执行；不要求在用户电脑保留仓库。后续使用者可以在自己的 Linux 或 Windows 计算环境复现。

## 仓库与固定原始版本

| 内容 | GitHub 地址 | 固定来源提交 |
|---|---|---|
| 整合工程 | [maritime-coalition-sim](https://github.com/Yanlululu/maritime-coalition-sim)，入口为 `usv_marine_monitoring_base/` | 具体交付提交见 GitHub 历史及实测交付清单 |
| ARBoids 原始备份 | [upstream-arboids-archive](https://github.com/Yanlululu/upstream-arboids-archive) | `67bfd8577c94b1e3a52deca4e77006eba1739c82` |
| HeteroMRTA 原始备份 | [upstream-heteromrta-archive](https://github.com/Yanlululu/upstream-heteromrta-archive) | `db51e29535e34bcaa8cb75f70be3fd28b0027988` |

计算环境内，`archive_refs.py` 从上表中账号自己的两份完整 GitHub 备份检出上述提交至同级 `refs/`，禁止覆盖已有不同版本，并将跟踪文件设为只读。新工程不向原始归档写文件。版本记录位于 `source_manifest.json`。Linux 原生保留 ARBoids 的 `train/Utils` 与 `train/utils` 两个大小写不同的目录；Windows 归档脚本需要文件系统允许启用该目录的大小写区分，无法启用时可在 WSL/Linux 建立归档。

## 一键运行

在拟使用的计算机器上检出整合仓库，进入 `usv_marine_monitoring_base/`。需要 Python 3.11 或更新版本（实测 3.12）。若默认 python3 较旧，可设 USV_BOOTSTRAP_PYTHON 指向 Python 3.12。默认入口会建立本工程 `.venv`、按 `requirements.txt` 安装依赖，并把新实验写入独立的 `runs/<模式>-<时间>/`。已有同名训练权重不会被悄悄覆盖。
    
复评交付模型前，先从 Release 下载完整权重、优化器状态与全部轨迹，在本工程目录解压（源码 Git 仓保留指标和训练日志，大文件位于发布包）：

    gh release download apf-ring-base-20261201 --repo Yanlululu/maritime-coalition-sim --pattern usv-marine-monitoring-artifacts.tar.gz
    tar -xzf usv-marine-monitoring-artifacts.tar.gz

下载需要此私有仓库的读取权限。随后可直接运行下方的 evaluate；smoke/research/long 会自行训练。


```bash
bash reproduce.sh archive       # 固定版本原始源码归档
bash reproduce.sh source-check  # 原版最小执行、动力学与核心网络数值对照
bash reproduce.sh smoke         # 最短的下层训练→上层训练→重载评估→轨迹核验
bash reproduce.sh research      # 本轮双层研究配置
bash reproduce.sh evaluate      # 重评 results/research/ 下的已训练权重
bash reproduce.sh long          # 百万底层步及长周期上层训练配置
```

指定远端计算目录内的解释器、输出目录或其他已训练权重：

```bash
USV_PYTHON=/path/to/venv/bin/python bash reproduce.sh research runs/experiment-01
USV_LOWER_WEIGHTS=runs/experiment-01/lower.pt \
USV_UPPER_WEIGHTS=runs/experiment-01/upper.pt \
bash reproduce.sh evaluate runs/reevaluation-01
```

PowerShell 7 入口使用同一 Python CLI：

```powershell
./reproduce.ps1 smoke
./reproduce.ps1 research -OutDirectory runs/experiment-01
./reproduce.ps1 evaluate -LowerWeights results/research/lower.pt -UpperWeights results/research/upper.pt
./reproduce.ps1 long
```

本版实测环境以 `results/` 内运行元数据为准；原版最小运行已使用 Linux、Python 3.12.3、NumPy 1.26.4、PyTorch 2.12.1+cu130、SciPy 1.17.1 与 Matplotlib 3.11.0。锁定 NumPy 1.26.4 是为了兼容未修改原仓中的数组转标量写法。`requirements.txt` 的 PyTorch 公共版本号允许对应 CPU/CUDA 构建；GPU 版需要与所用驱动匹配的 PyTorch 安装源。本版 Windows/PowerShell 完整训练尚未实测。ROS/Gazebo 和上游 Ray 分布式完整训练环境不属于上述最小执行结果，原仓自身的依赖说明保留在 `refs/`。

## 配置、分阶段入口与续训

| 配置 | 底层交互预算 | 上层预算 | 评价场景 | 用途 |
|---|---:|---:|---|---|
| `configs/smoke.json` | 96 控制交互步 | 2 次更新 × β2 | 单目标 3–6 艘；6/3、9/4 各 1 个种子 | 验证完整执行通路 |
| `configs/research.json` | 20,000 控制交互步，每 4 步一次 SAC 更新 | 128 次更新 × β4 | 单目标各规模 20 个种子；6/3、9/4 各 20 个种子，两种调度配对 | 有限预算研究运行 |
| `configs/long.json` | 1,000,000 控制交互步 | 10,000 次更新 × β10 | 增加 12/5，每种规模 100 个种子 | 后续长周期训练配方 |

表中均为配置预算，不是声称已完成的训练量。实际完成步数、更新次数、终态、权重及评价分母以落盘 JSONL、CSV 和 `RESULTS.md` 的实测清单为准。短程运行不代表训练收敛；本工程也不预设学习调度一定优于最近距离基线。一次底层交互步推进五个训练槽中的一个世界并写入该世界全部艇的转移，不能直接当作单艇转移数或一整秒。

```bash
# 任一入口均可单独使用；路径相对当前工程目录。
.venv/bin/python -B -X utf8 run.py lower --config configs/research.json --out runs/custom
.venv/bin/python -B -X utf8 run.py upper --config configs/research.json --out runs/custom \
  --lower-weights runs/custom/lower.pt
.venv/bin/python -B -X utf8 run.py evaluate --config configs/research.json --out runs/custom-eval \
  --lower-weights runs/custom/lower.pt --upper-weights runs/custom/upper.pt
```

续训前复制本次配置，将目标阶段的 `steps` 或 `updates` 提高到新的**总预算**，然后指定原实验目录。底层 replay `capacity` 与原 checkpoint 保持一致；课程起止与预算也应按实际研究设计登记，避免不知情地改变课程进度。

```bash
.venv/bin/python -B -X utf8 run.py lower --config configs/continued.json --out runs/custom --resume
.venv/bin/python -B -X utf8 run.py upper --config configs/continued.json --out runs/custom \
  --lower-weights runs/custom/lower.pt --resume
```

底层恢复策略、双 Q、目标网络、优化器、温度、回放和随机状态，再开始新的物理回合。上层恢复注意力策略、优化器和学习率调度，以更新序号派生场景/采样种子。上层训练冻结并记录底层权重摘要；续训和评估发现底层权重不一致时拒绝混用。若底层继续训练改变了权重，应建立新的上层实验，而非将旧调度权重当作同一冻结控制器上的续训。`schedule` 阶段可对给定底层权重连续执行上层训练与评估。

`research` 默认使用一个 CPU 线程。`long` 的设备为 `auto`；可在配置中明确选择 `cpu` 或 `cuda:0` 并调整 batch/线程。运行前结合其他任务的实际 GPU/RAM 占用安排计算预算，长配置不会自动提交付费云作业。

## 物理模型与确认条件

艇状态为 `x, y, yaw, surge, sway, yaw_rate`。船体刚体质量 400 kg，刚体艏摇惯量 450 kg·m²；包含附加质量后的惯性矩阵为 `diag(380,400,1430)`。保留原质量、科氏项、线性/二次阻尼、三轴海流扰动、双推进器与原积分顺序。每侧推力约束为 `[−500,1000] N`，归一化控制按 `clip(750a+250,−500,1000)` 映射。名义控制间隔 0.20 s，每次四个 0.05 s 显式积分子步，确认或调度截止可截短控制间隔。全部艇，包括空闲艇，都经共享 Actor–Boids 融合输出推力并实际积分。

观测目标有自身连续漂移/巡游趋势，同时对**所有**艇的当前位置产生紧支撑 APF 排斥。对艇标距离 `d`，作用系数为 `max(1−d/rho_target,0)^2`，指向远离艇的方向；在感知边界平滑归零。默认 `rho_target=22 m`，排斥合向量范数上限为 1；期望速度为自身趋势加 `1.4 L_agi` 倍排斥，限速 `1.65 L_agi m/s`。速度以 1.8 s 响应时间调整，加速度限制为 `0.7 L_agi m/s²`。目标在每个物理子步响应真实艇位置，完成后仍存在并参与全局安全检查。

目标确认要求其联盟中至少三艘艇同时处于 `[10,16] m` 环带，有效成员的最大相邻方位缺口（含跨 2π 的缺口）不超过 2.65 rad，所有艇艇及艇标距离严格大于 5 m，并连续保持 3 s。任何条件中断立即重置保持计时；增派本身不会把不满足的时间算作有效保持。碰撞判定覆盖跨联盟、空闲艇及已完成目标，并检查积分线段的相对最近距离；环带和方位阈值的子步内穿越也参与保持计时。这里的连续检查针对数值积分采用的分段线性轨迹，不构成真实海面航行安全保证。

环形引导根据当前半径误差和相邻方位缺口平衡形成径向/切向力，无固定泊位、预设测线或轨迹回放。Boids 保留分离、速度对齐与质心内聚，分离作用覆盖全队，避碰裕度参数为 `r_safe+0.5 m`；引导及有阻尼的推力映射适配移动观测环。

## 双层算法与原论文映射

| 来源模块 | 本工程入口 | 保留内容与任务适配 |
|---|---|---|
| ARBoids `train/envs/modules.py::WAMV` | `marine/dynamics.py` | 完整平面 3-DoF 双推进器、饱和、海流、原积分顺序；原常系数正规方程等价化为对角求解。 |
| `train/envs/TADgame.py` 的 Boids | `World.observation`、`World._angular_errors` | 分离、对齐、内聚；目标引导改为实时径向误差与周向缺口平衡，扩展全局间距项与持续保持所需阻尼。 |
| `train/policy/networks.py::ActorAdap` | `marine/lower.py::LowerPolicy` | 512 宽 Decision 主干，自艇/Boids 分支及邻艇逐项嵌入后取均值；动作条件 Adapter 输出 θ∈[0,1]，融合 `a=(1−θ)a_Boids+θa_DRL`。 |
| `CriticSAC` | `TwinCritic`、`ActionValue` | 两套独立 Q 网络及独立状态编码，联合编码原始 Decision 动作与实际 Adapter 权重。 |
| `train/policy/SAC.py` | `SharedSAC`、`marine/lower_train.py` | 重参数化高斯、稳定 tanh 对数密度、双 Q、目标网络软更新、自适应温度、实际交互回放、梯度数值检查。 |
| ARBoids 课程与 Adapter 探索 | `train_lower`、`LowerPolicy.behavior` | 四阶段提高 `L_agi`，新回合加入倍率扰动；Adapter 保留原公开代码的均匀探索噪声，并提供论文高斯噪声选项。 |
| 原场景观测、奖励、终止 | `World.observation`、`World._potential`、`World.step` | 27 维自艇/覆盖/Boids 特征、最多五个七维邻艇记录及有效掩码；奖励含距离、周向缺口、有效成员、保持进度、确认和碰撞；终态为全部确认/碰撞/超时。 |
| HeteroMRTA `attention.py` | `marine/attention.py` | Agent/Task 各一层 Encoder，两组双向 Cross Encoder 各两层，2 层 Global Decoder，8 头 MHA、512 宽 GLU、128 维嵌入、指针注意力及动作掩码；保留原参数名及层序。 |
| HeteroMRTA CFM，`worker.py`、`env/task_env.py` | `marine/scheduler.py`、[CFM 说明](docs/CFM.md) | 最大开放草案、同型能力/可用成员掩码、受阻池和决策重排。真实物理期间只允许 3–6 艘完整联盟。原版历史时刻回填改为当前物理时刻生效，详见下文。 |
| `worker.py::work`、`driver.py` | `marine/upper_train.py` | 同场 β 次独立采样的均值基线 REINFORCE，回报来自真实整批 Makespan 及超时/碰撞惩罚，Adam/学习率衰减与 checkpoint。 |
| 原版已发布 `model/save/checkpoint.pth` | `marine/transfer_init.py` | 可选加载完整原注意力主体与指针，输入投影映射到同型能力及实测几何量，再继续物理闭环 REINFORCE；不把原版权重称为本任务已训练权重。 |
| 原离散旅行/执行时间与位置更新 | `run_mission` → `World.step` | 替换为冻结下层策略驱动的真实推力积分，周期/确认事件、完成即释放、按原六维状态再调度；没有耗时代理。 |
| 最近距离对照 | `nearest_allocation` | 根据当前真实位置选择最近三艇组队，并向有余量的执行联盟增派；使用与学习调度完全相同的下层权重与物理世界。 |

底层训练覆盖 3、4、5、6 艘单目标联盟，另设 6 艘/2 目标的控制训练槽，其中开始为三艇执行、三艇空闲，确认后转派，便于训练同一控制器的空闲与接续行为。上层负责完整多目标联盟分配，不替换底层控制。

**CFM 的必要适配。** 原版 CFM 把某艇推迟得到的决定记成首次受阻时已执行，并允许冻结该艇状态。主动避碰目标的未来运动取决于所有艇轨迹，因此这些动作与真实时间因果闭环不兼容。本工程保留三项防死锁机制的同型映射；跨事件受阻艇持续物理推进，其下一次分配在当时生效。不能把此适配声称为原论文历史时刻回填行为的逐字复现，也不能直接引用原论文性能结论。[原论文](https://www.marmotlab.org/publications/73-RAL2025-HetMRTA.pdf)和[实现说明](docs/CFM.md)列出具体区别。

## 目录与实测产物

```text
计算工作目录/
├── refs/
│   ├── ARBoids/                      固定提交、只读原始源码
│   └── HeteroMRTA/                   固定提交、只读原始源码
└── usv_marine_monitoring_base/
    ├── README.md / LICENSE
    ├── source_manifest.json          原始版本与来源
    ├── archive_refs.py               原版归档
    ├── source_check.py               原版最小执行与核心模块对照
    ├── reproduce.sh / reproduce.ps1  一键入口
    ├── run.py / audit.py             训练、评估、落盘轨迹复算
    ├── requirements.txt
    ├── configs/                      smoke / research / long 配置
    ├── docs/CFM.md                   因果适配说明
    ├── RESEARCH_PLAN.md              研究状态与后续决策依据
    ├── marine/
    │   ├── dynamics.py               双推进器 3-DoF
    │   ├── world.py                  APF 目标、观测环、保持与全局安全
    │   ├── lower.py / lower_train.py 共享 SAC、Adapter、课程与回放
    │   ├── attention.py              完整注意力编码/解码网络
    │   ├── scheduler.py              事件调度、CFM、距离基线
    │   ├── upper_train.py            物理回合 REINFORCE
    │   ├── transfer_init.py          原版权重初始化
    │   └── evaluate.py / figures.py  配对评估与轨迹绘图
    ├── results/                      本次实际交付运行
    │   └── research/
    │       ├── lower.pt / upper.pt
    │       ├── lower_train.jsonl / upper_train.jsonl
    │       ├── lower_run.json / upper_run.json / evaluate_run.json
    │       ├── episodes.csv / summary.csv / paired.csv
    │       ├── traces/               每回合 NPZ 状态与 JSONL 调度事件
    │       └── figures/              由真实轨迹生成的图片
    └── runs/                         新复现结果，默认不纳入 Git
```

`lower.pt` 包含 SAC 训练状态与回放，`upper.pt` 包含注意力权重和所冻结下层的身份摘要。`episodes.csv` 每行一回合，所有碰撞和超时保留在分母中。`summary.csv` 的安全完成率和碰撞率来自实测终态；`success_mean_makespan_s` 仅对安全成功回合求均值，无成功时留空，不能用失败终止时间冒充完工时间。

`paired.csv` 保留相同初始场景的调度对照。由于目标会响应艇的位置，两种调度导致的目标轨迹可以不同；配对要求同初态、同物理参数与同外源扰动，不要求 APF 目标走同一条预设轨迹。多目标 Makespan 是最后一次确认发生时的真实物理时钟，失败没有 Makespan。轨迹 NPZ 保存时间、六维艇状态、目标位置、联盟、保持计时、最大缺口、有效数、确认标记与完成时刻；事件 JSONL 保存分配前后状态、释放/增派、实际时间间隔与积分步数。可用 `python -B -X utf8 audit.py <评估目录>` 从落盘轨迹独立复算。

## 来源与许可

底层来自 Tao 等的 [ARBoids 论文](https://arxiv.org/abs/2502.18549)及公开实现，上层来自 Dai 等的 [HeteroMRTA 论文](https://www.marmotlab.org/publications/73-RAL2025-HetMRTA.pdf)及公开实现。原始源码及本移植保留 Apache License 2.0；引用研究时应同时引用两个原始方法，并单独说明本任务的观测/奖励/APF/物理调度适配。原仓环境和网络最小执行是实现核查，实际算法表现只由本任务训练与留出评估决定。

