# 海上多艇任务仿真

这个仓库联调虚拟机动目标、艇队分配、持续合围判定和跨目标接续。两个示例均在 CPU 数值仿真中运行。调度选择会改变各艇随后回放的试验输入，任务何时完成则由模拟位置和连续保持时间决定。

## 运行

已有记录使用 Python 3.11、NumPy 2.4.3 和 PyTorch 2.10.0 CPU 生成。需要 Git 以及对本人三个私有仓库的读取权限。

```text
git clone https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim
python prepare_sources.py
python -m pip install -r requirements.txt
python -m marine_sim examples/two_sites.json --output results/two_sites.json
python -m marine_sim examples/six_vessels_three_sites.json --output results/six_vessels_three_sites.json
```

`prepare_sources.py` 从同一账户的备份检出项目固定的两个提交。ARBoids 原始树包含仅大小写不同的目录。准备脚本在工作目录检出本例使用的动力学路径，完整历史和原始文件树保存在独立镜像中。

## 两套上游实际承担的计算

| 来源 | 本仓库的一次调度或仿真步如何使用它 |
|---|---|
| [HeteroMRTA 个人镜像](https://github.com/Yanlululu/upstream-heteromrta-archive) · `db51e29` | 用原版 `AttentionNet` 加载仓库随附的 `best_model`，对当时允许分配的虚拟目标进行打分并选取。艇同型，每艇提供一个成员单位。已知保持时长、当前艇和目标位置、任务剩余成员数进入网络，未来完成时间不作为输入。 |
| [ARBoids 个人镜像](https://github.com/Yanlululu/upstream-arboids-archive) · `67bfd85` | 原版 `WAMV` 船模积分位置、航向和速度。示例按上层分配选用预先给定的双推进器输入记录。切换任务时更换输入记录，保留同一艘艇的运动状态。 |
| 本仓库 | 根据实际仿真帧计算有效成员数、环向最大缺口、艇队最小间距和连续保持时间。确认完成即释放成员，相同仿真时刻可以开始下一任务。 |

**当前验证范围是离线、非对抗虚拟目标联调。** 示例中的目标沿给定轨迹运动。下层使用预设输入回放，尚未接入按实时目标状态生成动作的 Boids–SAC 融合策略。HeteroMRTA 使用作者权重和适配后的观测，尚未在该任务上训练。示例的完成时间可用于复核数据流、判据和任务切换。算法性能需要另行评估。

## 可复算的样例结果

| 场景 | 实际事件 | 整批完工时间 |
|---|---|---|
| [三艇、两目标](examples/two_sites.json) | 三艇先执行 B，6.8 秒确认后，同一时刻从原位置接续 A。 | [8.8 秒](results/two_sites.json) |
| [六艇、三目标](examples/six_vessels_three_sites.json) | B、C 同时开始。2.0 秒完成 B，释放的三艇接续 A。C 在 1.6 秒处中断，之前累计的 1.4 秒清零，随后重新保持到确认。 | [5.4 秒](results/six_vessels_three_sites.json) |

这两组是为联调构造的算例。三个成员是示例最低有效成员数。距离区间、周向缺口、安全距离和保持时长都是配置项，示例数值不代表实船参数或定稿实验条件。

## 使用自己的虚拟场景

- 在 `tasks` 写入目标 ID 和时间、横坐标、纵坐标三列轨迹，单位为秒和米。任务可以指定 `team_size`，范围由 `criteria.min_members` 和 `criteria.max_members` 约束。
- 各艇可以给出 `task_inputs`，按任务 ID 选择预录的试验输入。每行是任务内时间和左右推力值。也可给出整段统一的 `inputs`，或用 `track` 回放已有仿真位置。每艘艇选用一种格式。两个示例都使用 `task_inputs`。船模输入以 0.2 秒为一步，已记录的位置和目标轨迹按时间插值。
- 调度先补齐已开始组队的任务，再在剩余资源能组成联盟的任务中选择。达到预设队伍规模后开始执行。当前基础策略在本次任务完成前保持这组成员。
- 输出中的 `events` 保存每次选择的可选目标概率、分配、保持中断、完成和释放。`frames` 保存每个采样时刻的艇位、虚拟目标位置、几何判据，并为 WAM-V 船模记录航向、世界坐标速度和艏摇角速度。
- 持续保持按连续合格采样区间累计，中断立即清零。艇队间距违规优先终止整批任务，超时也保留为失败记录。两种情况下 `batch_makespan_s` 均为空，并保留实际已执行时间。

两份上游保留自己的许可证及提交历史。原作者项目为 [taojy687/ARBoids](https://github.com/taojy687/ARBoids) 和 [marmotlab/HeteroMRTA](https://github.com/marmotlab/HeteroMRTA)。
