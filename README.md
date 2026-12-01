# 海上多艇任务数值仿真

本仓库在非对抗虚拟目标场景里运行两层策略。HeteroMRTA 根据当时可用的艇和任务状态分配成员。下层每 0.2 秒读取本艇运动状态、同组艇的航速和当前作业的参考航速。在弯道巡测场景中还读取本艇预定航向和实测艏摇角速度。ARBoids 原版自适应 Actor 计算学习动作及融合权重，左右推进器的实际输入交给原版 WAM-V 船模推进。达到连续合围条件才产生完成事件，释放的成员从当时的位置、航向和速度接续下一任务。

**物理场景包括定航向和有转弯的协同巡测。** 虚拟目标有独立轨迹，目标位置用于上层任务观测和几何验收。在二维巡测中，本艇按预先给定的全局时间—航向计划做反馈转向。规则侧使用巡速、组内速度对齐和航向保持，学习侧输出两个独立动作及其权重。当前结果仅适用于这类合作巡测条件。根据未预告目标的相对方位自主生成包围路线，以及 Gazebo/VRX 中的新场景验证，均尚未实现。

## 从私有仓库运行

已验证的环境为 Python 3.11、NumPy 2.4.3、PyTorch 2.10.0 CPU、Matplotlib 3.11.0 和 Git。账号需要三个项目的读取权限。

```text
git clone https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim
python -m pip install -r requirements.txt
python -X utf8 run_pipeline.py
```

默认入口加载定航向和弯道巡测各自的控制及调度权重，运行五个场景、故障对照和配对策略比较，并根据逐帧记录绘制实测航迹、任务时间线和航向。结果写入 `runs/latest`。从训练开始重建整套结果使用以下命令。训练采用单个 CPU 线程，每种场景先训练控制器，再冻结控制器训练调度策略。

```text
python -X utf8 run_pipeline.py --retrain --output runs/rebuilt
```

单独重跑弯道巡测使用 `--profile course`，单独重跑定航向使用 `--profile speed`。省略这个选项会执行两种条件。

入口从同一 GitHub 账户的独立镜像检出固定版本，无须原作者仓库在线。准备脚本仅在工作目录检出所用的 ARBoids 源码目录，以处理 Windows 上仅大小写不同的原始路径。两份完整 Git 历史分别保存在 [ARBoids 镜像](https://github.com/Yanlululu/upstream-arboids-archive)（`67bfd85`）及 [HeteroMRTA 镜像](https://github.com/Yanlululu/upstream-heteromrta-archive)（`db51e29`）。

HeteroMRTA 的公开仓库包含作者的调度权重。ARBoids 的固定提交含网络、学习器和船模，并未随 Git 发布示例提及的预训练权重，本仓库的两个 ARBoids Actor 均在巡测任务上从头训练。

## 已执行的训练与评估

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
