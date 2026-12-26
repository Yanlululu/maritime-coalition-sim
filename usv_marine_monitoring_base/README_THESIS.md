# 论文底座：统一任务、闭环执行与配置优化

这是 `thesis-foundation-v1` 的独立入口。旧 `foundation.py`、冻结的 `benchmarks_v12`、旧验收结果和恢复快照保留原义；不要把新协议的结果写回 v1.2 验收表。新代码在 `thesis/`，实际动力学和执行仍由 `env.World` 与原事件循环负责，不另建平行的物理仿真器。

## 使用范围

本版本落实前三个阶段：共同任务定义及时间接口；控制/多目标执行的故障定位、修复与重新训练；相同状态的真实配置评价、候选条件代价学习、关联采样和滚动执行。它提供第四章的可运行研究入口，不等于已经证明 Transformer 或关联采样优于全部对照方法。第五章的 Set Transformer、定制 ALNS 和正式论文结果不在本次实现范围内。

训练预算耗尽不等于收敛，某组开发场景成功不等于所有任务安全。开发结果和已知限制单列在交付报告中，不通过修改成功率门槛或删除失败样本制造通过结果。

## 环境与来源

建议 Python 3.11/3.12，安装工程的依赖和适合机器的 PyTorch。CPU 运行时显式限制线程，避免多个进程各自占满 CPU：

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

ARBoids 和 HeteroMRTA 子模块固定到原作者提交，新的 `.gitmodules` 直接使用公开作者仓库，不再依赖私人归档仓库的读取权限。来源与任务适配差异见 `docs/UPSTREAM_REUSE.md`。原作者源码文件均保留，不修改作者仓库。

原有注意力适配器检查需要单独的 SADCHER 研究缓存。它不是当前控制/配置优化入口的运行依赖，也不随本工程重新分发：

```bash
python baselines/attention_upstream/fetch_sadcher.py --source-root /path/to/SADCHER
SADCHER_SOURCE_ROOT=/path/to/SADCHER python thesis_foundation.py check -q
```

没有该缓存时，原有相关测试会明确跳过，不能把跳过写成执行通过。仅运行当前三个阶段的直接契约检查可使用 `python thesis_foundation.py check tests/thesis -q`。

## 第一阶段：一套任务定义

`thesis.protocol.adapt_scene` 深复制来源场景，生成新任务标识、父场景哈希和共同截止时刻。原目标速度、机动参数、艇体初始状态、物理积分和保持判据不变。开发比较的多目标共同截止时刻声明为 240 秒；单目标保留来源场景时限。这是新协议，不是对旧评测结果的重标记。

至少三名有效成员连续满足距离环带、最大周向缺口和安全条件才确认完成；中断立即重新计时。成员在派遣时占用，在真实确认时按原位置、速度同步释放。较晚的增援成员未到达，不妨碍原有足够成员先完成任务。规划器从不通过预测完成时刻释放真实成员。

`thesis.timing.RemainingEstimator` 的两个输出均从评价状态的当前时间起算。条件剩余时间包含接近、构型形成和保持，不能再加一次最晚成员到达时间。缺失时间或零概率条件下未定义的时间显式拒绝，不填造“成功耗时”。预计工期相对批次起点计算。名义释放状态保留成员级相对位置、航向与速度；默认预测只是透明的当前观测外推，不是精确终局队形或真实标签。

`thesis.objectives` 将严格字典序搜索与最终容差选解分开。存在零可靠性偏差方案时只在零偏差方案中选最短工期；否则以本轮最小偏差为固定基准，在非支配方案的容差带内选解。`CandidateScheduler` 是有限候选参考接口，不冒充改进 ALNS。`DistanceDispatcher` 只根据实际 IDLE 状态派遣完整联盟，适合验证确认、释放和接续。

## 第二阶段：修复执行，再训练

旧安全层只检查预测终点，可能遗漏预测区间内的风险。新 `IntermediateSafetyFilter` 加入区间内检查和修正后的约束复核，但保持观测信息边界、不超过 0.5 秒的预测视距及推进器限制。它仍是近似短时保护，不是无限时域安全保证；不可行的投影与实际碰撞照常记录。旧安全类仍用于历史复现。

`task-guidance-v3` 将规则期望速度设置为 3.2 m/s，使用较小的方位追赶增益，并根据可观测的接近速度和相遇方向提前调整规则动作。这是控制器规则，不是扩大公共安全层的预测权限。周期性独立到位匹配提供 `HungarianBoids` 对照；它既不是学习策略，也不是所提联合优化。

新的任务训练采用来源明确的确定性 Adapter 形式；历史条件高斯 Adapter 作为不同分布继续读取。两种形式不能隐式替换。训练包含真实物理积分、真实策略/双 Q 更新、共同安全层和真实空闲艇执行。回放只记录策略实际控制的在执成员，任务释放结束旧控制选项，不结束整个物理批次。

先生成相互独立的三个融合训练种子（示例为本次开发预算，并非收敛承诺）：

```bash
for seed in 41 73 109; do
  python thesis_foundation.py train-control --out results/thesis/control/fusion_seed_${seed} \
    --seed ${seed} --profile task-guidance-v3 --steps 20000 \
    --bc-steps 6000 --bc-updates 2000 --worlds 4 --threads 1
  python thesis_foundation.py export-actor --source results/thesis/control/fusion_seed_${seed}/final.pt \
    --out results/thesis/control/fusion_seed_${seed}/actor.pt
done
```

纯 SAC 必须独立训练且不使用教师/规则动作：

```bash
python thesis_foundation.py train-control --out results/thesis/control/sac_seed_41 \
  --mode sac --seed 41 --profile task-guidance-v3 --steps 20000 \
  --bc-steps 0 --bc-updates 0 --worlds 4 --threads 1
```

其余纯 SAC 种子使用相同入口。相同 RL 环境步数不代表相同总训练投入：融合方法的教师采集和 BC 更新必须另报。

`final.pt` 保存学习器、双 Q/目标网络、优化器、温度、回放、随机数状态和实际计数。`actor.pt` 是逐张量完全相同的紧凑推理导出，不是重选或平均权重。导出的参数、执行协议、规则配置及物理/控制代码必须匹配。不能把初始化模型、仅 BC 模型或旧环境权重当作新任务 RL 控制器。

续训必须使用完整检查点和新目录，保留原种子、模式与训练设置。例如将融合 seed 41 的总预算延长到 40,000 步：

```bash
python thesis_foundation.py train-control --resume results/thesis/control/fusion_seed_41/final.pt \
  --out results/thesis/control/fusion_seed_41_continued --seed 41 --steps 40000 \
  --bc-steps 6000 --bc-updates 2000 --worlds 4 --threads 1
```

续训恢复学习器、回放和随机数状态，从新物理回合开始；不重复 BC，不宣称中断时的在途轨迹被逐步续接。父检查点哈希和新增步数单独记录。

## 第三阶段：真实配置数据到在线选择

本次固定 seed 41 最终步控制器用于配置数据，不根据后续代价模型或评测结果挑选下层种子。每个采样状态先保存完整快照及全部候选计划，再从同一状态运行真实闭环未来，包含所有失败配置。原状态、控制器状态和随机状态恢复后，首个候选重复核对。主联盟配置固定，外部联盟继续反馈控制。

状态覆盖三至六艇、不同机动与外部活跃联盟。预声明采样点为 0/6/12/24/36/48 秒，以及保持进度达到 25%/60%（上限 60/72 秒）。提前终止的来源留在 unavailable 记录中，不回退、不替补。达到上限但未达到保持阶段的状态按实际状态保留，不伪称保持样本。

```bash
python thesis_foundation.py collect-configurations \
  --checkpoint results/thesis/control/fusion_seed_41/actor.pt --profile task-guidance-v3 \
  --out results/thesis/config_train --split train --seed-start 28151000 \
  --states 320 --horizon 5 --workers 4
python thesis_foundation.py collect-configurations \
  --checkpoint results/thesis/control/fusion_seed_41/actor.pt --profile task-guidance-v3 \
  --out results/thesis/config_dev --split dev --seed-start 29151000 \
  --states 128 --horizon 5 --workers 4
```

三艇保留全部六种匹配；较大规模采用几何候选、上一匹配及随机匹配。参数同时覆盖统一系数和异质向量。所有候选、来源种子、状态、模型和实际执行设置均可核对。训练/验证按来源种子分组隔离，不能将同一来源的不同配置随机拆分。

`thesis-config-observation-v2` 输入只包含当前观测和候选配置：成员运动、参考方位与融合系数；外部艇的可观测运动及当前分工；其他任务当前进度；当前目标、保持进度及剩余时限。内部目标机动模型只用于离线产生标签，不进入预测网络或在线筛选。

```bash
python thesis_foundation.py train-cost --train results/thesis/config_train \
  --dev results/thesis/config_dev --out results/thesis/cost_transformer \
  --architecture transformer --epochs 40 --seed 41
python thesis_foundation.py train-cost --train results/thesis/config_train \
  --dev results/thesis/config_dev --out results/thesis/cost_pooled_mlp \
  --architecture pooled_mlp --epochs 40 --seed 41
```

模型使用可变规模掩码、候选条件交互编码和组内排序损失。验证同时报告代价误差、组内排序、真实选解遗憾和被选配置的碰撞情况。辅助碰撞输出不是第五章的校准安全完成概率，更不是安全证书。模型绑定特征代码、物理/控制代码、下层权重、执行参数及预测时域，拒绝语义不匹配的调用。

`MixedCEM` 为各匹配维护概率与参数中心，按参考方位对齐中心化残差估计共享协方差，再映回成员。提供独立采样、角色对齐关联采样、按艇编号关联采样三种机制，均记录实际独立候选数量、边界裁剪和运行时间。边界裁剪只作用于搜索变量的数学区间，不强迫学习 Adapter 落入某个性能区间。

```bash
python thesis_foundation.py evaluate-configured \
  --checkpoint results/thesis/control/fusion_seed_41/actor.pt \
  --cost-model results/thesis/cost_transformer/best.pt \
  --out results/thesis/configured_dev --count 6 --workers 4 \
  --methods ArrivalCost+Fusion independent correlated_roles correlated_members
```

线上仅使用网络评价。优选配置在下一个配置周期内按可观测目标恒速外推进行动力学安全复核；这是独立于公共 0.5 秒安全层的候选检查。筛选不读取目标隐藏模式，不把离线真实未来当线上信息。无可用候选时保留当前配置并明确记录。实际任务仍由 `World` 的真实积分与事件决定，预测分数不能确认任务或释放成员。

`trajectory.npz` 保存物理轨迹、融合前后动作、安全介入和保持进度；`events.jsonl` 保存任务派遣/完成；`configurations.jsonl` 保存配置选择与包含安全筛选的耗时。整批成功率保留所有失败，完成时间只在成功条件下报告，跨方法时间比较另给共同成功样本数。

## 结果边界

正确性、实验可运行性与创新结论分别报告。当前三个阶段通过执行记录和契约检查验收，不要求人为规定某算法必须胜出或成功率必须落入预设区间。正式 eval/holdout 未用于调参或选权重。后续论文性能结论还需要冻结完整比较协议、充分训练和正式对照试验；开发中的负结果不能删除。
