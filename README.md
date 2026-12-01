# 海上多艇任务数值仿真

本仓库在非对抗虚拟目标场景里运行两层策略。HeteroMRTA 根据当时可用的艇和任务状态分配成员。下层每 0.2 秒读取实际航速、同组艇的航速和当前作业的参考航速，用 ARBoids 原版自适应 Actor 计算融合动作，并交给原版 WAM-V 船模推进。达到连续合围条件才产生完成事件，释放的成员从当时的位置、航向和速度接续下一任务。

**本版的物理场景是预设航向的协同巡测。** 虚拟目标有独立轨迹，目标位置用于上层任务观测和几何验收。船速由反馈控制生成，航向由试验预先给定。下层的规则项采用适配巡测的速度对齐规则。自由转向、依据目标相对方位主动形成合围构型，以及 Gazebo/VRX 上的新场景验证均尚未实现。

## 从私有仓库运行

已验证的环境为 Python 3.11、NumPy 2.4.3、PyTorch 2.10.0 CPU 和 Git。账号需要三个项目的读取权限。

```text
git clone https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim
python -m pip install -r requirements.txt
python -X utf8 run_pipeline.py
```

这条入口使用仓库随附的两个已训练模型，重新运行三个场景和故障对照。默认结果写入 `runs/latest`。从训练开始重建整套结果使用以下命令。训练采用单个 CPU 线程，控制和调度训练依次进行。

```text
python -X utf8 run_pipeline.py --retrain --output runs/rebuilt
```

入口从同一 GitHub 账户的独立镜像检出固定版本，无须原作者仓库在线。准备脚本仅在工作目录检出所用的 ARBoids 源码目录，以处理 Windows 上仅大小写不同的原始路径。两份完整 Git 历史分别保存在 [ARBoids 镜像](https://github.com/Yanlululu/upstream-arboids-archive)（`67bfd85`）及 [HeteroMRTA 镜像](https://github.com/Yanlululu/upstream-heteromrta-archive)（`db51e29`）。

## 已执行的训练与评估

| 组成 | 训练、重载及执行 |
|---|---|
| 巡测速控 | 原版 `ActorAdap`、双 Q 网络、`SAC.learn` 与 `WAMV`。从头训练 6,400 个双艇时步，共 12,800 条艇级经验和 6,385 次参数更新。独立进程重载[巡测 Actor](models/survey_actor.pt)。四个留出巡速条件的平均绝对误差为 0.01486 m/s，纯规则为 0.01485 m/s。[训练记录](results/control_training.json) |
| 成员调度 | 加载作者 `AttentionNet` 的 `best_model`，使用同场景多轨迹回报均值作基线，用仿真实际结果进行 REINFORCE 更新。8 轮、每轮 6 条采样轨迹，8 轮都有非零参数更新。独立进程重载[巡测调度模型](models/survey_allocator.pt)。同一模板的 6 个留出位置扰动中，原权重和微调权重均完成 6/6，成功样例平均完工时间分别为 5.43 秒和 4.60 秒。[训练与逐例配对结果](results/allocation_training.json) |

当前三个联调样例的下层学习动作权重约为 0.000001 至 0.000020，实际动作几乎全部来自规则项。航速留出误差也相近。这些数据证明训练、推理和融合执行链路有效，不能据此主张 SAC 比规则控制更好。上层的六个扰动同属一个模板，尚无跨任务性能结论。第一轮探索训练的速度控制误差为 0.347 m/s，三艇两目标只完成其一，原权重及不利结果保存在[开发记录](results/development)。

## 端到端结果

| 场景 | 实际事件 | 整批完工时间 |
|---|---|---|
| [三艇、两个漂移目标](examples/closed_loop_passage.json) | A 在 17.6 秒完成，三艇当时转入 B。两个目标都达到保持要求。 | [20.0 秒](results/closed_loop/closed_loop_passage.json) |
| [六艇、三个目标](examples/closed_loop_fleet.json) | 两个联盟并行，A 在 2.0 秒完成，其成员转入 C。最后完成的是 B。 | [4.2 秒](results/closed_loop/closed_loop_fleet.json) |
| [四艇、运行中增派成员](examples/closed_loop_staffing.json) | 初始三艇在岗，第四艇在 0.8 秒加入。2.2 秒保持中断，重新连续达标后完成。 | [9.6 秒](results/closed_loop/closed_loop_staffing.json) |

三组分别实际执行 300、123、188 次艇级反馈计算。在三艇场景中保持同一调度模型、初态和目标轨迹，只将推进力置零，65 秒内完成 0/2。另两次运行分别触发初始间距违规和任务超时。[场景汇总](results/closed_loop/summary.json) · [故障与零推进对照](results/closed_loop/mechanism_checks.json)

## 场景与结果接口

- `tasks[].track` 是虚拟目标的时间、横坐标和纵坐标序列。时限、保持时长、距离区间、有效成员数、最大周向缺口及安全间距写在场景配置中。示例值用于数值联调。
- `vessels[].survey_speeds_m_s` 给出每项巡测作业开始前已知的参考航速。选择作业会改变速度参考。反馈控制只读取参考航速、实测航速、同伴航速和上一命令，左右推进器等推力。每艘艇的物理状态贯穿整批任务。
- 基础调度先填满已开始组建的联盟，再在可用成员足够的任务间选择。任务可设置 `team_size`，并通过 `staffing_updates` 声明任务开始后何时增加人员需求。由策略在合法选项中给空闲艇分配工作，资源不足时等待。
- 从连续合格的相邻采样时刻累计保持时长，中断后清零。全艇队安全间距违规优先终止整批任务。输出保留超时、间距违规及未完成任务，失败批次的完工时间为空。
- 每个算例的 JSON 包含 `events` 和 `frames`。可查成员选择概率、加入和释放时间、位置、航向、速度、保持进度，以及每艇每步的实际融合系数与两类动作。记录是离散仿真采样的证据。
- 还可回放已有位置记录，或用预录输入推进 WAM-V。最初的[三艇](examples/two_sites.json)和[六艇](examples/six_vessels_three_sites.json)算例保留为对照。上表三个正式联调算例使用在线速度反馈。

两份上游保留原许可证及提交历史。原作者项目为 [taojy687/ARBoids](https://github.com/taojy687/ARBoids) 和 [marmotlab/HeteroMRTA](https://github.com/marmotlab/HeteroMRTA)。
