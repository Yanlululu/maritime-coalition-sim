# 海上多艇连续任务数值仿真

主程序在一片虚拟海域内调度七艘观测艇。最先公布的两项作业分别服务溶氧浮标和浊度参照站，随后发布第三项漂流仪采样作业。每艘艇在整批任务中保有同一个 WAM-V 动力学实例。每项作业有自己的开工人数、连续采样时长、截止时间和预定测线。[任务输入](examples/coastal_mission.json) · [程序入口](run_mission.py)

这是合作式海上采样场景。仪器有独立位置记录，每艇每项作业的测线事先公布。上层使用已发布仪器的位置，下层使用本艇参考航向和实测运动状态。未知机动船舶的自主合围和本场景的 Gazebo/VRX 执行仍未实现。

两份原始 Git 仓库已完整存档，当前运行程序采用其中一部分。ARBoids 直接提供了 WAM-V 动力学、自适应 Actor、双 Q 网络与 SAC 更新。本仓库为巡测编写了规则动作、观测、奖励和训练循环。HeteroMRTA 直接提供了注意力网络及初始权重。海上任务观测编码、分配限制、成员释放和调度训练循环由本仓库实现，原始任务环境和 Ray 训练入口未在海上主程序中执行。

## 从完整轨迹核实形成、保持与恢复

`python -X utf8 -m marine_sim.recorded_archive` 读取保存的记录，用原任务配置和每帧观测艇、仪器的位置重新判定几何条件，核对成员和交接事件。整个分析只使用 Python 标准库。每一段列出首次与末次有效采样、首次无效采样、下次有效采样以及有观测支持的时长。同帧增派前后各有一次判定，两者之间经过的时间为零。程序会拒绝中间缺帧的完整轨迹，采样间隙中的确切转变时刻不可从这些数据辨识。[分析代码](marine_sim/recorded_archive.py) · [逐项结果与原始记录索引](results/recorded_coverage.json)

8 份完整轨迹共有 435 帧、538 次任务几何观测和 19 次作业。其中 14 项在开工帧即有效，5 项在开工后首次有效。四艇记录的一项作业在 2.2 秒首次观测到中断，6.0 秒重新有效，重新累计 3.6 秒后于 9.6 秒确认完成。七艇主任务的三项作业开工即有效，其 13 秒完工记录能验证保持计时与成员接续。另有 7 条失败终局记录缺少逐帧位置，无法据此还原首次有效或恢复时间。归档中包含重复场景，这些计数描述记录本身。

## 运行一场任务

已验证的环境为 Python 3.11、NumPy 2.4.3、PyTorch 2.10.0 CPU、Matplotlib 3.11.0 和 Git。账号需要三个项目的读取权限。

```text
git clone https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim
python -m pip install -r requirements.txt
python -X utf8 run_mission.py
```

默认入口载入随仓库保存的两个近岸巡测模型，执行这场任务。结果写入 `runs/mission`。原入口 `python -X utf8 run_pipeline.py` 也执行同一场任务。从这份任务配置开始重训并执行整批作业，可运行以下命令。

```text
python -X utf8 run_mission.py examples/coastal_mission.json --train --output runs/coastal-trained
```

下层训练从各艇各工单的预定巡速及航向计划采样，使用 ARBoids 的 `ActorAdap`、双 Q 学习器、SAC 更新和 WAM-V 船模。上层从 HeteroMRTA 作者公开权重初始化，用冻结的下层执行整批作业，以实际终局更新分配策略。程序随后重新加载两套权重，保存一场从首帧至结束的完整记录。替换 JSON 可更改任务。已有控制器和调度器的权重可以分别通过 `--controller` 和 `--allocator` 传入。

任务配置中的 `duty_rosters` 声明可出勤的艇，默认执行 `full_watch` 七艇班。需要执行四艇班时使用 `--roster short_watch`。两班服务同一组仪器，使用同一组时限和测线。下层已在三项作业的 88 个双艇测线片段上完成 6,385 次 SAC 更新。最初的满编训练中，各次排程都在 13 秒结束，上层参数没有变化。加入四艇值班名单后，调度训练的 8 轮中有 3 轮获得非零更新。[下层任务训练](results/coastal_mission/control_training.json) · [上层任务训练](results/coastal_mission/allocation_training.json) · [首次满编训练记录](results/development/coastal_full_watch_training.json)

### 一次出航里两层怎样衔接

1. 工单到达发布时间后进入调度器的观测。HeteroMRTA 根据已公开作业、空闲艇、在岗艇和未完成的连续采样时长分配成员。增派名额可以在作业中途开放。
2. 分配结果决定每艇读取哪一项作业的巡速及测线。每 0.2 秒，控制器依据实测速度、航向和艏摇重新计算左右推力，船模更新位置和运动状态。
3. 执行层从实际艇位计算采样覆盖、有效成员数量和安全间距。连续有效才累计采样时长，中断后重新计时。此时还差多少有效采样时间会进入下一次分配时的任务和成员特征。这是已测进度，不含对未来航行耗时的预测。
4. 已确认任务释放成员。某个工单到期也会释放其成员，其余工单继续执行。全队间距违规则终止整批。释放时的艇位、航向、速度和艏摇状态贯穿后续空闲和接续作业。

输出中的 `mission.json` 保存任务定义、模型身份、全部分配事件、逐帧推力和船模状态。`jobs.json` 给出每个工单的发布、开始、首次达标、终止时间以及每次跨工单交接两端的艇状态。`mission.png` 根据实际运行记录画出航迹、工单时间线和换班艇航向。[任务执行记录](results/coastal_mission/mission.json) · [工单与成员接续](results/coastal_mission/jobs.json) · [实测任务图](results/coastal_mission/mission.png)

七艇实跑中，两座固定站在 0 秒同时开工。2 秒时溶氧站增派一艇，两站当时分别还差 6 秒和 4 秒有效采样。漂流仪工单在 3.2 秒发布，需四艇开工。浊度站在 6 秒释放三艇，溶氧站在 8 秒释放四艇。随后漂流仪收到前三艇和刚从溶氧站释放的一艇，连续采样 5 秒，于 13 秒完成。记录中可直接读到三次等待 2 秒后接续和一次同帧接续。

研究方法可以在程序中更换。`marine_sim.engine.run(scene, policy=..., controller=...)` 接收控制器和分配器对象。调度模块实现 `choose`，返回当前艇的工单及分配概率。二维运动模块实现 `course_commands`，接收各艇的已知测线及实测反馈，返回左右推进输入。现有的任务时钟、成员状态和船模可以直接复用。[任务引擎](marine_sim/engine.py) · [原版注意力网络适配](marine_sim/allocation.py) · [二维控制接口](marine_sim/course_control.py)

入口从同一 GitHub 账户的独立镜像检出固定版本，无须原作者仓库在线。准备脚本仅在工作目录检出所用的 ARBoids 源码目录，以处理 Windows 上仅大小写不同的原始路径。两份完整 Git 历史分别保存在 [ARBoids 镜像](https://github.com/Yanlululu/upstream-arboids-archive)（`67bfd85`）及 [HeteroMRTA 镜像](https://github.com/Yanlululu/upstream-heteromrta-archive)（`db51e29`）。

HeteroMRTA 的公开仓库包含作者的调度权重。ARBoids 的固定提交含网络、学习器和船模，并未随 Git 发布示例提及的预训练权重，本仓库的两个 ARBoids Actor 均在巡测任务上从头训练。

## 早期定航向和弯道算例

早期五个场景和结果保存在 `results/closed_loop`。需要重放这批既有场景时使用 `python -X utf8 run_pipeline.py --profile all`。

| 组成 | 训练、重载及执行 |
|---|---|
| 定航向控制 | 原版 `ActorAdap`、双 Q 网络、`SAC.learn` 与 `WAMV`。从头训练 6,400 个双艇时步，共 12,800 条艇级经验和 6,385 次参数更新。独立进程重载[定航向 Actor](models/survey_actor.pt)。四个留出巡速条件的平均绝对误差为 0.01486 m/s，纯规则为 0.01485 m/s。[训练记录](results/control_training.json) |
| 弯道控制 | 使用同一套原版 Actor 和 SAC 实现，独立训练左右推进动作及融合系数。6,400 个双艇时步，6,385 次更新。留出试验的融合控制航向误差为 5.57147°，规则为 5.57146°，航速误差分别为 0.015676 和 0.015676 m/s。[二维 Actor](models/course_actor.pt) · [训练记录](results/course_training.json) |
| 成员调度 | 从作者 `AttentionNet` 的 `best_model` 分别在上述两种控制条件下训练。使用同场景多轨迹回报均值作基线，用整批任务的实际结果做 REINFORCE 更新。两组都完成 8 轮、每轮 6 条采样轨迹的训练，8 轮均有非零更新。每组以全新进程重载自己的最终模型，并与作者权重在相同的 6 个留出位置扰动上评估。[定航向模型](models/survey_allocator.pt) · [二维模型](models/course_allocator.pt) · [定航向配对结果](results/allocation_training.json) · [二维配对结果](results/course_allocation_training.json) |

五个场景的下层学习动作权重约为 0.000001 至 0.000020，实际推力主要来自巡测参考航速、速度对齐和航向保持规则。这些规则是在本仓库为协同巡测编写的。两种控制模型的留出误差均与纯规则接近。上层六个扰动同属一个模板，两种航行条件下作者权重和巡测权重均完成 6/6，平均完工时间分别为 5.43 和 4.60 秒，跨任务性能仍待评估。第一轮探索训练的速度控制误差为 0.347 m/s，三艇两目标只完成其一，原权重及不利结果保存在[开发记录](results/development)。

## 端到端结果

| 场景 | 实际事件 | 整批完工时间 |
|---|---|---|
| [三艇、两个漂移目标](examples/closed_loop_passage.json) | A 在 17.6 秒完成，三艇当时转入 B。两个目标都达到保持要求。 | [20.0 秒](results/closed_loop/closed_loop_passage.json) |
| [六艇、三个目标](examples/closed_loop_fleet.json) | 两个联盟并行，A 在 2.0 秒完成，其成员转入 C。最后完成的是 B。 | [4.2 秒](results/closed_loop/closed_loop_fleet.json) |
| [四艇、运行中增派成员](examples/closed_loop_staffing.json) | 初始三艇在岗，第四艇在 0.8 秒加入。2.2 秒保持中断，重新连续达标后完成。 | [9.6 秒](results/closed_loop/closed_loop_staffing.json) |
| [弯道三艇、两个漂移目标](examples/course_passage.json) | A 在 15.4 秒首次达标，持续至 17.8 秒后三艇接续 B。实测航向相对初值最大改变 29.78°。 | [20.2 秒](results/closed_loop/course_passage.json) |
| [弯道六艇、三个目标](examples/course_fleet.json) | A、B 同时开工，A 的成员在 2.0 秒转入 C。C 在 4.0 秒完成，B 在 4.2 秒完成。实测最大转角 11.30°。 | [4.2 秒](results/closed_loop/course_fleet.json) |

五组分别执行 300、123、188、303 和 123 次艇级反馈计算。在两个三艇案例中将推进力置零，65 秒均完成 0/2。保持平均推力且强制左右推力相等时，弯道三艇的航向变化从 29.78° 降为 0°，仍在 20.4 秒达到两项任务的采样覆盖要求。因此该案例验证了实际转弯和成员接续，单靠任务成功不足以证明转向控制的收益。间距违规和超时也分别触发了对应终止事件。[场景汇总](results/closed_loop/summary.json) · [实测航迹、任务时间线及航向](results/closed_loop/tracks_and_tasks.png) · [定航向故障对照](results/closed_loop/mechanism_checks.json) · [弯道故障及等推力对照](results/closed_loop/course_mechanism_checks.json)

五个场景分别交叉比较了两套调度权重（作者公开版、巡测训练版）与两种控制（学习动作与规则融合、纯巡测规则），共 20 次完整仿真。两组六艇案例在首次分配时都出现了分歧。作者权重给第一艘艇选择 B，巡测训练权重选择 A，整批完工时间从 6.0 秒降至 4.2 秒。其余案例的工期相同。固定调度权重后，五个案例的完成数和工期在两种控制下均相同。[定航向配对明细](results/closed_loop/speed_component_comparison.json) · [弯道配对明细](results/closed_loop/course_component_comparison.json)

## 场景与结果接口

- `tasks[].track` 是虚拟目标的时间、横坐标和纵坐标序列。时限、保持时长、距离区间、有效成员数、最大周向缺口及安全间距写在场景配置中。示例值用于数值联调。
- `vessels[].survey_speeds_m_s` 给出每项巡测作业已知的参考航速。定航向控制使用等推力。弯道试验另在 `course_track_rad` 中给出每艘艇按全局时间插值的绝对航向，船模使用独立左右推力、实测航向和艏摇。每艘艇的物理状态贯穿整批任务。
- 每艇向 HeteroMRTA 提供同一种能力，空闲艇按场景列表顺序获得决策机会。基础调度先填满已开始组建的联盟，再在可用成员足够的任务间选择。任务可设置开工人数 `team_size`。可选的 `staffing_updates` 在指定时刻开放增派名额，资源不足时可以继续作业。完成仍取决于当时的有效成员数、覆盖和保持时长。这里的增派机会由场景给定，上层网络负责在可选作业之间分配成员。
- 从连续合格的相邻采样时刻累计保持时长，中断后清零。全艇队安全间距违规优先终止整批任务。输出保留超时、间距违规及未完成任务，失败批次的完工时间为空。
- 每个算例的 JSON 包含 `events` 和 `frames`。可查成员选择概率、加入和释放时间、位置、航向、速度、保持进度，以及每艇每步的实际融合系数与两类动作。记录是离散仿真采样的证据。
- 还可回放已有位置记录，或用预录输入推进 WAM-V。最初的[三艇](examples/two_sites.json)和[六艇](examples/six_vessels_three_sites.json)算例保留为对照。五个反馈场景的动作均在仿真中逐步计算。

两份上游保留原许可证及提交历史。原作者项目为 [taojy687/ARBoids](https://github.com/taojy687/ARBoids) 和 [marmotlab/HeteroMRTA](https://github.com/marmotlab/HeteroMRTA)。
