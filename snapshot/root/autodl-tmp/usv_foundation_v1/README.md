# Multi-USV Marine Monitoring Foundation

独立的民用海洋观测研究底座，从 `c3e4d25` 重构。主线为**事件调度 → 可配置 Boids/SAC 融合 → 全局安全筛选 → Fossen 3-DoF → 持续环形观测确认**。所有任务时长、训练奖励和数据标签均由真实数值积分产生。

`v1.0-foundation` 的全部实测门禁通过：4,800 个单目标回合、800 个多目标回合、两种控制策略各三个种子的训练，以及本地/服务器完整 pytest 与 smoke。见 [完整报告](FOUNDATION_REPORT.md)、[权重及发布资产索引](RESULTS_FOUNDATION.md) 和 [模型校验清单](MODEL_MANIFEST.json)。融合权重接近零，GenericALNS 未显示普遍优势；这些结果均原样报告。

当前主入口是 `foundation.py`（`run.py` 仅转发）。旧 HeteroMRTA 网络、训练入口和 `upper.pt` 归档于 `baselines/archived_rl_scheduler/`，不参与主线。原始公开仓库保存在独立 GitHub 归档：

- [ARBoids 原始归档](https://github.com/Yanlululu/upstream-arboids-archive)，上游提交 `67bfd8577c94b1e3a52deca4e77006eba1739c82`。
- [HeteroMRTA 原始归档](https://github.com/Yanlululu/upstream-heteromrta-archive)，上游提交 `db51e29535e34bcaa8cb75f70be3fd28b0027988`。

本阶段不实现 Transformer/Correlated CEM、Set Transformer 或三类创新 ALNS 算子。标准接口、真实数据采集器、时序解码与评测器已预留，后续模型直接替换接口实现。

## 环境与最小复现

建议 Python 3.12。先安装适合机器的 PyTorch CPU/CUDA 版本，再安装 `requirements.txt`。测量服务器使用 Python 3.12.3、PyTorch 2.12.1+cu130、NumPy 1.26.4；Windows 契约测试使用 PyTorch 2.10.0+cpu、NumPy 2.4.3。CPU 推理可运行所有评测；训练建议 GPU。

```bash
python -m pip install -r requirements.txt
python -X utf8 foundation.py smoke --out results/smoke-foundation
python -X utf8 foundation.py check --out results/check-foundation
```

smoke 会执行小规模真实 SAC 更新、加载权重、完整物理任务、确定性 rollout 和两套数据采集。它只验证功能通路，不代表训练收敛或 100 场景性能。`check` 额外运行完整 pytest，并保存实际命令、退出码、日志与 SHA256。重复运行请选择新输出目录；已有训练必须显式续训。

Linux `bash reproduce.sh smoke`、Windows `./reproduce.ps1 smoke` 提供同样入口。完整长周期复现：

```bash
python -X utf8 foundation.py full --out results/reproduction --workers 16 --training-workers 8
```

该命令依次执行测试、smoke、三种子融合与独立纯 SAC 训练、全部冻结回归、数据采集及门禁报告。一次只运行一个重训练作业。并行数应低于实际 CPU 配额并留出内存余量。所有子命令均支持 `--help`。

## 模块与物理定义

```text
env/          Fossen 动力学、异质机动目标、扫掠距离、持续保持、FSM、快照
control/      完整 ARBoids MOE/Decision/Adapter/twin-Q SAC、Boids 引导、匹配与 rollout
scheduling/   事件循环、硬约束、效能接口、时序解码、四种调度基线
scripts/      三种子训练、两套数据采集、smoke、检查与报告
figures/      可复现图件入口（实测图也由报告脚本生成）
data/         600 个冻结初始场景、JSON Schema、精确状态序列化
tests/        物理、保持中断、快照、状态机、配置、强化学习与调度契约测试
baselines/    只读历史 RL 调度器和旧训练入口
```

- 同型艇状态为 `[x,y,psi,u,v,r]`；质量对角为 `[380,400,1430]`，线性/二次阻尼分别 `[100,100,980]` / `[150,150,950]`。双推进器各限于 `[-500,1000] N`，半艇宽 `1.25 m`。保留三自由度耦合，不设置艇体位姿或速度来模拟移动。
- 新内核采用 [Fossen 官方模型](https://www.fossen.biz/html/marineCraftModel.html) 的显式反对称科氏力结构。它修正旧源码的速度旋转及随机艏摇累加语义，不能宣称与旧 WAM-V 实现逐位等价。
- `dt_sim=0.05 s`，`dt_control=0.2 s`，`dt_config=1 s`，调度常规检查 `12 s`，另有启动、确认释放和风险触发。
- 有效环带 `[13,19] m`，参考半径 `16 m`，最大周向缺口 `160°<pi`，全局安全距离 `5 m`，连续保持 `8 s`。任一条件中断立即重置计时；积分段内部越界也纳入监测。
- 目标模式包括匀速、转弯、正弦、APF 和相对方位规避，场景明列速度、转率、机动与截止时限。确认目标由外部接管，保留其末位置作为静态安全障碍。
- 成员从 IDLE→APPROACHING↔ENGAGED→RELEASED→IDLE；释放两次状态转换具有同一物理时间戳，既有成员不中途撤换。每联盟 3–6 艘，可从空闲成员增援。
- 共用 safety filter 观察所有活跃/空闲艇及所有目标，预测动力学并将避让要求映射为有界推力。实测零碰撞不等于形式化安全定理。

```python
from env import World
from env.scenarios import generate_scene
from control.controller import FusionController
from control.rollout import RolloutCost

world = World(generate_scene(4, 1, 123, split='train'))
controller = FusionController('path/to/fusion_checkpoint.pt', baseline='ARBoids')
world.set_coalition_config([0, 1, 2, 3], [.1, .2, .3, .4])
snapshot = world.save_state()
cost = RolloutCost(world, controller).rollout_cost(snapshot, [0, 1, 2, 3], [.2]*4, 12.0)
# 调用方状态已无损恢复；cost 来自同一初态下真实闭环积分。
world.restore_state(snapshot)
```

`pi[k]` 表示排序后的第 k 个联盟成员对应哪个环形槽位。`lambda` 是学习动作权重；先融合，再过统一 safety filter 和推力限幅。外部固定配置可覆盖自适应融合权重。`BaseScheduler.schedule(global_state)` 返回新联盟、即时增援与完整未来计划。解析效能估计仅用于排序/解码，从不推进物理时钟。

## 训练、全部基线与数据

```bash
python -X utf8 -m control.train --config configs/foundation_fusion.json --seed 41 --out results/train-fusion41
python -X utf8 -m control.train --config configs/foundation_sac.json --seed 41 --out results/train-sac41
# 其余独立种子为 73、109；汇总驱动会顺序运行全部六个作业：
python -X utf8 foundation.py train --out results/training --workers 8
# 显式续训，总步数必须大于已保存步数：
python -X utf8 -m control.train --resume results/train-fusion41/lower.pt --steps 160000 --out results/train-fusion41
```

MOE 三分支、512 宽 Decision、动作条件 Adapter、两个独立联合动作 Q 和 SAC 训练算法均保留。可选规则模仿初始化与真实 SAC 更新单独计数；纯 SAC 为独立训练、固定 lambda=1 的基线，不能暗用融合 Actor 冒充。五点开发集稳定性只是经验判据。完整日志记录预算耗尽、超时、碰撞和模型选择，不能把步数多写成收敛。

冻结集是 `3_1/4_1/5_1/6_1/6_3/9_4` 各 100 个 JSON，原始字节与生成器版本已登记于 `data/benchmarks/manifest.json`。所有基线共享相同初态；目标 APF 使不同策略产生不同的内生目标轨迹。冻结集作为工程回归集使用，未来创新论文应另设未触碰的测试集。

```bash
python -X utf8 evaluate_foundation.py single --out results/single --workers 16 \
  --checkpoint 41=FUSION41.pt --checkpoint 73=FUSION73.pt --checkpoint 109=FUSION109.pt \
  --checkpoint SAC:41=SAC41.pt --checkpoint SAC:73=SAC73.pt --checkpoint SAC:109=SAC109.pt
python -X utf8 evaluate_foundation.py multi --out results/multi --workers 16 --checkpoint 41=FUSION41.pt
python -X utf8 scripts/collect_ch4_rollout_data.py --out results/ch4 --checkpoint FUSION41.pt --states 48 --workers 16
python -X utf8 scripts/collect_ch5_efficacy_data.py --out results/ch5 --checkpoint FUSION41.pt --states 48 --workers 16
```

单目标比较 Boids/SAC/ARBoids/ArrivalCost+Fusion；多目标比较 NearestDistance/Fixed3Parallel/NoReinforcement/GenericALNS，统一挂载同一融合权重。GenericALNS 只有通用随机移除/贪心修复，其搜索结果实际决定当前可启动联盟；暂未引入创新算子或自适应算子权重。效能代理未校准，某基线效果较差必须保留。

评测逐回合保存 JSON、轨迹 NPZ 与事件 JSONL；互斥终态为安全完成、队内碰撞、跨联盟/空闲艇碰撞、艇-目标碰撞、超时。失败的成功 Makespan 为 null，不填入成功耗时均值。输出还包含中位数、标准差、推理与调度耗时、各目标真实确认时间、动态融合权重与安全干预次数。

Ch4 对同一精确状态采样多个匹配/融合配置，记录 J、分项与可行性。Ch5 保存变长成员相对特征、有效/增援状态、任务几何和期限，以及真实未来确认、剩余时间或删失标签。达到某保持阶段必须先真实运行；不能直接改计时器或位置。Schema 及语义验证入口在 `data/`。

## 报告与发布条件

实际报告入口为 `FOUNDATION_REPORT.md`，完整证据在发布包 `results/foundation/`。机器报告、数据 Schema 与命令说明另见 `FOUNDATION_README.md`。报告必须读取实测结果；缺失输出 MISSING，不得打通过标签。

```bash
python -X utf8 scripts/build_foundation_report.py --evaluation results/single --evaluation results/multi \
  --training results/train-fusion41 --training results/train-fusion73 --training results/train-fusion109 \
  --training results/train-sac41 --training results/train-sac73 --training results/train-sac109 \
  --ch4 results/ch4 --ch5 results/ch5 --checks results/check-foundation/actual_checks.json \
  --out results/report --hash-all-evidence --fail-on-incomplete
```

日志、权重、数据及图件通过 SHA256 对应。只有全部必需门禁通过后才发布 `v1.0-foundation`；本 README 中的命令不代表该次运行已完成。完整失败尝试也保留在实验归档，不从报告中掩盖。
