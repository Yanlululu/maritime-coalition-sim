# Multi-USV Marine Monitoring Foundation

独立的民用海洋观测研究底座，从 `c3e4d25` 重构。主线为**事件调度 → 可配置 Boids/SAC 融合 → 全局安全筛选 → Fossen 3-DoF → 持续环形观测确认**。所有任务时长、训练奖励和数据标签均由真实数值积分产生。

本分支针对 `v1.0-foundation` 的目标难度不足、融合坍塌、基线重合、调度代理失准及数据量不足进行 `v1.1-foundation` 返工。最终状态以 [实测报告](FOUNDATION_REPORT.md) 与 `acceptance_gates.json` 为准；训练中或开发集诊断不计作最终验收。v1.0 的原始报告、权重和失败边界保留在 [历史发布](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.0-foundation)，其 100% 单目标结果不能充当新场景性能证据。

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
python -X utf8 foundation.py full --out results/v11/reproduction --workers 16 --training-workers 6 --calibration-horizon 180
```

该命令读取已经冻结的 dev/eval 库，完成三种子融合与独立纯 SAC 训练、测试/smoke、dev 效能标定、4,800 单目标及 2,400 多目标评测、数据采集和自动验收报告。不会现场生成或覆盖评测场景。默认顺序训练六个策略；已有正式训练可加 `--skip-training --training-root results/v11/main_training`，缺少平台期、独立种子或源码来源的权重会被拒绝。并行数应低于实际 CPU 配额并留出内存余量。所有子命令均支持 `--help`。

## 模块与物理定义

```text
env/          Fossen 动力学、异质机动目标、扫掠距离、持续保持、FSM、快照
control/      完整 ARBoids MOE/Decision/Adapter/twin-Q SAC、Boids 引导、匹配与 rollout
scheduling/   事件循环、硬约束、效能接口、时序解码、四种调度基线
scripts/      三种子训练、两套数据采集、smoke、检查与报告
figures/      可复现图件入口（实测图也由报告脚本生成）
data/         dev/eval 各600个冻结初始场景、JSON Schema、精确状态序列化与反退化验收
tests/        物理、保持中断、快照、状态机、配置、强化学习与调度契约测试
baselines/    只读历史 RL 调度器和旧训练入口
```

- 同型艇状态为 `[x,y,psi,u,v,r]`；质量对角为 `[380,400,1430]`，线性/二次阻尼分别 `[100,100,980]` / `[150,150,950]`。双推进器各限于 `[-500,1000] N`，半艇宽 `1.25 m`。保留三自由度耦合，不设置艇体位姿或速度来模拟移动。
- 新内核采用 [Fossen 官方模型](https://www.fossen.biz/html/marineCraftModel.html) 的显式反对称科氏力结构。它修正旧源码的速度旋转及随机艏摇累加语义，不能宣称与旧 WAM-V 实现逐位等价。
- `dt_sim=0.05 s`，`dt_control=0.2 s`，`dt_config=1 s`，调度常规检查 `12 s`，另有启动、确认释放和风险触发。
- 有效环带 `[13,19] m`，参考半径 `16 m`，最大周向缺口 `160°<pi`，全局安全距离 `5 m`，连续保持 `8 s`。任一条件中断立即重置计时；积分段内部越界也纳入监测。
- 目标模式包括匀速、转弯、正弦、APF 和相对方位规避，场景明列速度、转率、机动与截止时限。确认目标由外部接管，保留其末位置作为静态安全障碍。
- 成员从 IDLE→APPROACHING↔ENGAGED→RELEASED→IDLE；释放两次状态转换具有同一物理时间戳，既有成员不中途撤换。每联盟 3–6 艘，可从空闲成员增援。
- 共用 safety filter 观察所有活跃/空闲艇及所有目标，用同一目标模型和 Fossen 方程批量预测，考虑转向响应并复核有界联合推力候选。记录风险触发、候选数量及预测不可行次数；有限候选筛选是经验安全措施，不等于形式化安全定理。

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
python -X utf8 -m control.train --config configs/foundation_v11_fusion.json --seed 41 --out results/train-fusion41
python -X utf8 -m control.train --config configs/foundation_v11_sac.json --seed 41 --out results/train-sac41
# 其余独立种子为 73、109；汇总驱动会顺序运行全部六个作业：
python -X utf8 foundation.py train --out results/training --workers 6
# 显式续训，总步数必须大于已保存步数：
python -X utf8 -m control.train --resume results/train-fusion41/lower.pt --steps 160000 --out results/train-fusion41
```

MOE 三分支、512 宽 Decision、动作条件 Adapter、两个独立联合动作 Q 和 SAC 训练算法均保留。v1.1 Adapter 使用可重参数化条件 Gaussian，经 tanh 映射至 [0,1]，概率密度包含半区间 Jacobian；Decision 与 Adapter 分别学习熵温度。行为采样、Q 目标和 Actor 更新使用同一分布，不夹死自适应 lambda。模仿初始化仅训练 Decision，与真实 SAC 更新单独计数；纯 SAC 独立训练且 lambda=1。五点开发集稳定性只是经验判据。`lower.pt` 保存双 Q、目标网络、优化器、温度、回放与 RNG，供显式续训；`stable_best.pt` 与验证快照是注明类型的推理权重，不能冒充完整续训状态。

纯 SAC 的“纯”指融合前执行动作全部来自其独立学习策略。相同 MOE 观测仍提供 Boids 引导特征，初始化仍可采用明确记录的规则模仿，执行仍经公共安全筛选；这不是去除所有规则知识与安全模块的消融实验。

`data/benchmarks_v11/dev` 和 `data/benchmarks_v11/eval` 各含 `3_1/4_1/5_1/6_1/6_3/9_4` 六组、每组 100 个 JSON；两分区种子不重叠，原始字节、生成器身份及冻结时间均登记。单目标四规模有意共享目标种子，便于配对考察规模效应。非均匀、同侧追击与交叉态势，以及低/中/高机动均纳入。目标参数只允许已接线的模式适用字段；元数据与物理参数明确区分。旧 `data/benchmarks` 仅为历史 v1.0 回归。所有新基线共享同一 eval 初态；APF 反馈可使内生目标轨迹不同。不得用 eval 结果调参后仍称其为未触碰测试。

```bash
python -X utf8 evaluate_foundation.py single --out results/single --workers 16 \
  --checkpoint 41=FUSION41.pt --checkpoint 73=FUSION73.pt --checkpoint 109=FUSION109.pt \
  --checkpoint SAC:41=SAC41.pt --checkpoint SAC:73=SAC73.pt --checkpoint SAC:109=SAC109.pt
python -X utf8 evaluate_foundation.py multi --out results/multi --workers 16 \
  --checkpoint 41=FUSION41.pt --checkpoint 73=FUSION73.pt --checkpoint 109=FUSION109.pt \
  --efficacy-calibration results/calibration/efficacy_calibration.json
python -X utf8 scripts/collect_ch4_rollout_data.py --out results/ch4 --checkpoint FUSION41.pt --states 240 --horizon 20 --workers 16
python -X utf8 scripts/collect_ch5_efficacy_data.py --out results/ch5 --checkpoint FUSION41.pt --states 2592 --sampling-protocol pressure-v2 --seed-start 2600000 --horizon 180 --workers 16
```

单目标比较固定/局部方位 Boids、独立 SAC、无全局重指派的 ARBoids、到位时间匈牙利指派的 ArrivalCost+Fusion。多目标四方法 NearestDistance/Fixed3Parallel/NoReinforcement/GenericALNS 对每个种子使用相同融合权重。GenericALNS 包含随机/最差/相关三种通用破坏、贪心/Regret-2 两种修复、历史得分与轮盘赌权重更新，以及模拟退火接受准则；无未来定制创新算子。12 个规模×机动单元由 dev 真实完成及耗时标定，任何估计值只参与规划，不修改真实任务时钟。多目标评测会核对标定数据是否包含对应控制器 SHA。缩减场景、方法或种子必须显式 `--allow-partial`，不计为完整门禁。

评测逐回合保存 JSON、轨迹 NPZ 与事件 JSONL；互斥终态为安全完成、队内碰撞、跨联盟/空闲艇碰撞、艇-目标碰撞、超时。失败的成功 Makespan 为 null，不填入成功耗时均值。输出还包含中位数、标准差、推理与调度耗时、各目标真实确认时间、动态融合权重与安全干预次数。

Ch4 对同一精确状态采样多个匹配/融合配置，记录 J、分项与可行性，并检验组内代价变化。Ch5 保存变长成员相对特征、有效/增援状态、任务几何和期限，以及真实未来确认、剩余时间或删失标签。达到某保持阶段必须先真实运行；不能直接改计时器或位置。预测窗截断标记为右删失，不伪装成碰撞或任务截止失败；窗口应先在 dev 预注册，不事后筛掉正负样本。采集器支持分片、断点恢复和身份校验；Schema 与信息量门禁见 `data/README.md`。

正式 Ch5 使用独立开发试验确定的 `pressure-v2` 风险富集时限设计，完整保留抽样概率、实际阶段及未能到达所请求阶段的记录。其失败比例不能解释为自然海洋任务风险。规划代理仅由另行采集的 `natural` dev 轨迹标定，代码拒绝将 pressure 数据用于该校准。

## 报告与发布条件

实际报告入口为 `FOUNDATION_REPORT.md`，v1.1 全链路证据位于所指定的复现输出目录。机器报告和命令契约另见 `FOUNDATION_README.md`。七项反退化门禁与工程门禁都必须读取实测结果；缺失证据不得记通过。

```bash
python -X utf8 scripts/build_foundation_report.py --evaluation results/single --evaluation results/multi \
  --training results/train-fusion41 --training results/train-fusion73 --training results/train-fusion109 \
  --training results/train-sac41 --training results/train-sac73 --training results/train-sac109 \
  --ch4 results/ch4 --ch5 results/ch5 --checks results/check-foundation/actual_checks.json \
  --dataset data/benchmarks_v11/eval --dev-dataset data/benchmarks_v11/dev --scenario-audit results/scenario_audit.json \
  --out results/report --hash-all-evidence --fail-on-incomplete
```

日志、权重、数据及图件通过 SHA256 对应。只有全部必需门禁通过后才发布 `v1.1-foundation`；本 README 中的命令不代表该次运行已完成。完整失败尝试保留在实验归档。发布前核对源码状态、凭据扫描、完整续训权重与推理权重类型，上传后验证资产身份。
