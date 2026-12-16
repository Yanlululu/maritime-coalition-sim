# Multi-USV Marine Monitoring Foundation

独立的民用海洋环境观测研究底座：事件调度 → Boids/SAC 融合 → 短视距安全投影 → Fossen 三自由度积分 → 持续环形观测确认。任务耗时、奖励与标签均来自闭环物理积分，规划代理不推进物理时钟。

当前是基于 `745a1d8` 的 **v1.2 整改工作区，尚未验收发布**。工程通路通过不等于性能门禁通过。当前结果见 [acceptance_gates.json](acceptance_gates.json)。下次正式评测的状态以新生成的 `FOUNDATION_REPORT.md` 和 `acceptance_gates.json` 为准。历史报告和权重保留在对应标签及发布包，不能证明新版本性能。[研究记录](RESEARCH_PLAN.md)和[冻结验收定义](docs/V1_2_ACCEPTANCE.md)记录实测、失败与后续工作。

本次不实现 Transformer/Correlated CEM、Set Transformer 或未来定制 ALNS 算子。旧上层 RL 调度器及 upper.pt 归档保留。原始 [ARBoids](https://github.com/Yanlululu/upstream-arboids-archive) 和 [HeteroMRTA](https://github.com/Yanlululu/upstream-heteromrta-archive) 参考源码不修改。

## 安装与核心检查

使用 Python 3.11 或更新版本，安装 requirements.txt 和适合机器的 PyTorch CPU/CUDA 包。训练前测量实际资源配额与其他研究负载，显式设置进程和线程数。

```bash
python -m pip install -r requirements.txt
# SADCHER 上游未声明许可证：仅取得外部研究缓存，不打包分发作者代码。
python -X utf8 baselines/attention_upstream/fetch_sadcher.py --source-root /path/to/cache/SADCHER
python -X utf8 foundation.py smoke --out results/v12/smoke --sadcher-source-root /path/to/cache/SADCHER
python -X utf8 foundation.py check --out results/v12/checks --sadcher-source-root /path/to/cache/SADCHER
```

check 运行 55 项核心 pytest 和真实 smoke，绑定执行时源码、JUnit、日志与结构化收据的 SHA-256。smoke 包含少量真实 SAC 更新、闭环步进、快照重放及两套数据采集。注意力适配器使用两个上游完整网络做真实前向，明确标为随机初始化、未训练。只验证接口及硬约束。

Linux `bash reproduce.sh check ...` 和 Windows `./reproduce.ps1 check ...` 转发相同参数。所有子命令支持 --help。重复实验使用新输出目录，续训需显式请求并保留来源。

## 模块与物理定义

| 模块 | 职责 |
|---|---|
| env/ | Fossen 动力学、目标机动、持续保持、扫掠碰撞、状态机与快照 |
| control/ | 完整 MOE/Decision/Adapter、双 Q SAC、Boids、角色匹配与 rollout |
| scheduling/ | 事件、硬约束、名义时序、效能接口、通用 ALNS、注意力适配器 |
| data/ | 冻结 train/dev/eval、采样设计、Schema 与门禁 |
| scripts/ | 训练、评测、采集、证据检查、报告与打包 |
| tests/ | 55 项核心契约 |

活动联盟使用训练后的控制器。IDLE 艇由 `scheduling/execution.py` 的共同待命执行层控制。该层只用当前艇/活跃目标位置及相对速度计算反应式让行，使用原推进器伺服与同一个 0.5 s 安全护栏。它没有经过 RL 训练，不改活动成员动作或 λ。正式评测与两套数据采集统一使用该层，并记录版本、覆盖掩码及源码 SHA，不能把待命表现归功于单目标 SAC 学习。

| 参数 | 值或规则 |
|---|---|
| 同型艇状态 | [x,y,psi,u,v,r]。水相对体速度与地固流速分开 |
| 质量/惯量对角 | [380,400,1430] |
| 线性/二次阻尼 | [100,100,980] / [150,150,950] |
| 每侧推进器、半艇宽 | [-500,1000] N。1.25 m |
| 物理/控制/配置步长 | 0.05 / 0.2 / 1.0 s |
| 常规调度周期 | 12 s，另有启动、确认释放和风险事件 |
| 环带、参考半径 | [13,19] m。16 m |
| 最大缺口、连续保持 | 160° < pi。8 s |
| 全局安全距离 | 5 m，包含跨联盟与空闲艇 |
| 安全预测视距 | 0.5 s，目标仅用观测位置/速度恒速外推 |
| 联盟规模 | 3–6。单艇单任务。不撤换在执成员 |
| 单目标自然截止窗口 | 生成规则 55–85 s，与初始接近距离匹配 |
| 高机动目标最大航速上限 | USV 满推稳态 10/3 m/s 的 65%–80%。不等同于实际航速 |
| 高机动目标巡航设定 | 上述上限的 90%–97%。实际轨迹速度另行实测报告 |

动力学保留纵荡、横荡、艏摇耦合及推力饱和，不靠设置位姿移动。反对称科氏矩阵明确修正原版 WAM-V 的速度旋转/随机艏摇累加语义，不声称与旧实现逐位等价。

有效成员不足三艘、最大周向缺口超限或安全距离违规时，保持时间立即归零。积分段内部也检查越界。积分精确停在最早未完成任务截止时刻，拒绝迟到确认。已确认目标立即退出任务和障碍集合。成员按真实位姿与速度在同一时刻 RELEASED→IDLE，历史状态仅供审计。

安全层不调用目标内部模型，不搜索长时域轨迹。它只投影存在短时碰撞风险的当前有界推力，不能保证消除所有碰撞，也不代替控制器解决长期交叉航迹。

## 控制与调度接口

```python
from env import World
from env.scenarios import generate_scene
from control.controller import FusionController
from control.rollout import RolloutCost
world = World(generate_scene(4, 1, 123, split='train'))
controller = FusionController('fusion_seed_41/stable_best.pt', baseline='ARBoids')
world.set_coalition_config([0, 1, 2, 3], [.2, .4, .6, .8])
snapshot = world.save_state()
cost = RolloutCost(world, controller).rollout_cost(snapshot, [0, 1, 2, 3], [.2]*4, 12.)
world.restore_state(snapshot)
```

角色 0 朝目标瞬时速度前方，低速时用观测航向，其余顺时针编号。pi[k] 为成员到角色的映射，输入 lambda 按成员排列。输出包括逆映射及角色对齐权重。Top-K 几何/交叉预筛保留上一周期及邻近交换。Rollout 仅冻结主联盟配置，外部活跃联盟继续正常反馈，之后精确恢复状态。

四基线：Boids 用局部角色引导。纯 SAC 用 67 维几何/运动学观测、零 BC，从随机初始化学习。ARBoids 用 69 维融合观测和完整 MOE/Decision/条件高斯 Adapter/联合双 Q。ArrivalCost+Fusion 额外用独立预计到位时间匈牙利匹配。Adapter 不夹至验收区间、不固定学习权重。动作先融合，再过统一安全层及推力限幅。[控制说明](control/README.md)给出网络、观测和来源契约。

Boids 分量当前的期望速度上限为 2.2 m/s。艇体零横荡、零艏摇、无流条件下的双推进器满推力平衡航速为约 3.333 m/s。两者不能混为同一上限：纯 SAC 直接输出推力，融合方法中的学习分量也可使用规则速度设定之外的推力余量。因此，整体性能差异不能仅归因于联盟配置学习。报告从实际源码提取规则参数，并单列冻结场景中的有效配置。此处披露未改变任何控制设置。

BaseScheduler.schedule(global_state) 输出当前组队、即时增援及完整未来计划。可等待在执成员真实释放后再下发完整 4–6 艇联盟。NoReinforcement 允许变规模与等待，仅禁止中途增援。Fixed3Parallel 固定三艇。GenericALNS 有三种通用破坏、两种修复、历史得分轮盘赌、自适应权重与模拟退火。

名义状态预测采用观测目标恒速与释放端点近似，不是精确未来队形。在执剩余时限为 deadline-t，待启动为 deadline-b_j。可靠性短缺差在 epsilon_p=0.01 内时比较 makespan。集合候选用固定最小短缺参考的容差带选择，避免非传递两两排序循环。

## 训练与完整回归

下列入口用于发起新实验。要接手暂停时的第三轮训练，请先按[恢复说明](../recovery/README.md)取回原始训练目录与对应代码。这里的默认预算与第三轮使用的预算不同。

data/benchmarks_v12/{train,dev,eval} 各六组、每组 100 个冻结场景，分区互斥，单目标规模按同一目标种子配对。冻结在主训练之前。final_holdout 仅保留独立种子配置，本次不生成/读取。权重选择只使用 dev，禁止以 eval 分数修改冻结考卷或选权重。

```bash
python -X utf8 foundation.py train --out results/v12/main_training \
  --train-library data/benchmarks_v12/train --dev-library data/benchmarks_v12/dev \
  --workers 2 --threads 2 --device cpu
# 完整链：六模型、dev标定、4800单目标+2400多目标、数据、报告与门禁
python -X utf8 foundation.py full --out results/v12/reproduction \
  --sadcher-source-root /path/to/cache/SADCHER --workers 8 --training-workers 2
# 或使用已完成且来源一致的正式六模型
python -X utf8 foundation.py full --out results/v12/reproduction \
  --skip-training --training-root results/v12/main_training \
  --sadcher-source-root /path/to/cache/SADCHER --workers 8
```

独立种子 41/73/109。默认融合最大 400,000、纯 SAC 最大 600,000 真实环境步，课程预算 80,000 步。五点 dev 经验平台要求至少 140,000 RL 步及 60,000 SAC 更新。预算耗尽不会自动判定收敛。融合 BC 与 RL 分开记账，纯 SAC 强制 bc_updates=0。

lower.pt 含双 Q、目标网络、优化器、回放、温度与 RNG。stable_best.pt 是标注类型的推理权重。续训核对不可变源码、场景清单、模式、种子，并追加父检查点 SHA 链，不重写原始来源。旧模型不能隐式填充维度后冒充 v1.2。

## 自然闭环数据与发布

```bash
python -X utf8 foundation.py collect-ch4 --checkpoint results/v12/main_training/fusion_seed_41/stable_best.pt \
  --states 240 --horizon 20 --out results/v12/ch4 --workers 4
python -X utf8 foundation.py collect-ch5 --checkpoint results/v12/main_training/fusion_seed_41/stable_best.pt \
  --scenario-dataset data/benchmarks_v12/train --split train --states 4000 \
  --out results/v12/ch5 --workers 4
```

Ch4 至少 15,000 真实闭环标签、25% 邻近外部活跃联盟，每个同状态配置组均需代价差异。Ch5 预声明 4,000 自然时限尝试，目标至少 3,000 标签。阶段不可用则留账，不补抽、不终局回退、不删失败、不设 30 秒终局窗口。要求至少 25% 实际增援和 12%–45% 自然失败，不满足即 FAIL。精确 P/Q 指向声明的实验参考分布，不代表海洋任务现实发生率。详见 [数据 Schema 与设计](data/README.md)。

采集开始前，manifest 绑定全部状态 ID。Ch4 在每个状态的首条候选 rollout 前保存完整配置计划。续采核对原计划，完整验收核对所有状态、候选和汇总文件。分片缺项只能标记为未完成。缺少新契约的历史数据不会自动补造计划或升级为正式证据。Ch5 同时列出原始标签失败比例与 P/Q 加权的实验条件风险，并记录重复源场景数。

最终报告给出五类互斥终局、高机动规模梯度、推理/调度耗时、实际等待/增援、曲线与轨迹 PDF。证据链绑定六主模型及全部原始轨迹、事件、数据、场景和源码 SHA。七组门禁全部 PASS 才允许发布 v1.2-foundation。缺证据、未收敛或要求的排名不成立均保留 FAIL。
