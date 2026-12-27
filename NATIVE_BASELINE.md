# 原生基础算法：控制与联盟调度

本分支 `rebuild/native-baselines-20261227` 从原作者实现重建基础学习，不加载上一版任务适配代码。旧代码、场景和实验仍保存在分支 `foundation/phase-1-3-20261226`（`0761195`）及原 Releases；main 和历史结果没有改动。

工作树已移除额外的速度增强、提前/切向避让、独立到位匹配、投影安全层、规则待命、配置预测/搜索、调度包装器和全部 GitHub Actions 工作流。原作者 Boids、动力学与碰撞判据属于算法本体，不删除。

ZIP 源码包已展开两份 `refs`，解压后可直接安装依赖并运行；只有 Git 检出方式需要初始化子模块。

## 源码与算法

`refs/ARBoids` 和 `refs/HeteroMRTA` 是两份完整公开源码，固定提交分别为 `67bfd8577c94b1e3a52deca4e77006eba1739c82`、`db51e29535e34bcaa8cb75f70be3fd28b0027988`。ARBoids 的原始 ActorSAC、ActorAdap、CriticSAC、TADEnv 和 WAMV 直接参与执行，不使用缩小的替代网络。

`core/sac.py` 包含完整双 Q 目标、策略更新、温度优化和目标网络软更新；与作者 `policy/SAC.py` 进行实际 4096 批量的逐张量对照。`core/replay.py` 保留原来的逐艇存储、float64 缓冲及有放回采样。`core/training.py` 实现采样、课程、逐步学习、评估和完整在途回合续训。

确定性 Adapter 没有额外熵项。原作者将融合策略目标熵设为 -3，虽然其对数概率来自两维 Gaussian Decision；本轮保留并披露，不静默改为 -2。没有教师数据、行为克隆、额外 Critic 预热或人为限制融合权重。

## 基础训练

ARBoids 配置文件与作者原文件相同：网络宽度 512、小批量 4096、学习率 0.0001、折扣 0.99、目标软更新系数 0.005、随机预热 50000 步、总预算 1000000 步、每 5000 步评估。恢复原课程和原融合探索；预热后每个环境步更新一次，首次更新按作者计数顺序发生在第 50000 步。SAC 和普通残差策略独立训练；纯 SAC 不接收 Boids 特征。

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python train.py --config configs/arboids.yaml --out results/arboids_seed41 --seed 41
python train.py --config configs/sac.yaml --out results/sac_seed41 --seed 41
python train.py --config configs/residual.yaml --out results/residual_seed41 --seed 41
```

从仓库根目录运行；`--device cuda:0` 使用可用 GPU，`--threads` 指定线程。依赖固定为本轮实际运行的 Python 3.13 / PyTorch 2.10.0 / NumPy 2.3.5 环境。作者原依赖仍在子模块中，其 NumPy 要求为 1.x；同环境代码等价不代表复现作者论文环境或成绩。当前实际执行范围见 `VALIDATION.json`，不能把配置中的百万步当成已执行步数。

## 续训与评估

```bash
python train.py --config configs/arboids.yaml --out results/segment1 --seed 41 --stop-at 60000
python train.py --config configs/arboids.yaml --out results/segment2 --seed 41 --resume results/segment1/final.pt
python evaluate.py --checkpoint results/segment2/final.pt --seed-start 91000000 --count 100 --out results/arboids_evaluation.json
python evaluate.py --boids --seed-start 91000000 --count 100 --out results/boids_evaluation.json
python -m pytest -q
```

`--stop-at` 只分段执行，不缩短百万步课程。完整检查点包含策略、双 Q、目标 Q、三个优化器、温度、回放、随机数、艇体/目标状态及当前回合，不从随机新回合重新开始。`actor.pt` 仅用于推理，`final.pt`/`latest.pt` 用于续训。每段使用新输出目录；只加载可信检查点。精确续训拒绝静默更换数值环境、设备和算法设置。

评估使用固定配对种子并恢复训练随机状态；这是对作者驱动的明确改动。所有失败保留，不按评估成绩选中间权重。检查只覆盖实际 SAC 数值更新、物理训练顺序、回放、在途续训和评估隔离，不设置预期成功率。

## 原生 HeteroMRTA 训练与评估

`mrta/` 现已接通原生算法，不采用旧的“网络打分后枚举联盟”包装器。执行直接调用作者的 `AttentionNet`、`TaskEnv` 和 `Worker.run_episode`，每个成员决策后立即更新环境，再计算后续成员的观测与动作掩码。保留原任务的异构能力、等待、给定服务时间和任务完成事件；没有把这些外生时间伪称为论文的持续合围时间。

训练保留 128 维完整注意力网络、每个场景 10 次 POMO 轨迹、组内平均回报基线、2048 条决策的 REINFORCE 更新、Adam 学习率 1e-5、梯度裁剪 100 和原学习率衰减。`--micro-batch` 仅分块累加完整 2048 条样本的平均损失，再进行一次优化器更新，不是缩小训练批量。默认不加入熵奖励，也不使用双 Q 或伪造的任务效能模型。

本入口采用明确标注的串行调度，不声称重现作者 16 个 Ray 工作者的异步采样顺序。原 Ray 训练驱动仍完整保留在 `refs/HeteroMRTA/driver.py`。串行版本消除了额外部署依赖，未替换网络或序列决策算法；完整复现实验仍需独立验证。

```bash
# 每个 group 对应同一原生场景上的 10 次完整 POMO 采样；预算由调用者明确给出。
python heteromrta.py train --groups 20000 --out results/heteromrta_seed41 --seed 41
# 分段执行并恢复同一实验，保留原预算、经验余量和随机数。
python heteromrta.py train --groups 20000 --stop-at 512 --out results/mrta_part1
python heteromrta.py train --groups 20000 --resume results/mrta_part1/final.pt --out results/mrta_part2
python heteromrta.py evaluate --checkpoint results/mrta_part2/actor.pt --weights-key model --count 100 --out results/mrta_eval.json
# 作者公开权重只能显式标记为作者格式，不能当作本轮训练产物。
python heteromrta.py evaluate --checkpoint refs/HeteroMRTA/model/save/checkpoint.pth --author-checkpoint --weights-key best_model --count 100 --out results/mrta_author_eval.json
```

`mrta/training.py` 保存网络、原驱动基线网络、优化器、学习率调度器、尚未成批的决策样本、丢弃计数、评估种子、随机数和已完成组数。在完整 POMO 组之间精确续训；未保存的在途组不会被冒充已经完成。原驱动成批更新后丢弃不足一批的余量，本实现保留这一规则并明确记账。成批更新发生前的余量则必须随检查点保存。

作者 `Worker.work` 将轮次位置参数传给 `training`，轮次为零时会误入非训练分支。新入口以明确的 `training=True` 调用 `run_episode`，包括第零组。与作者非零组的原始轨迹和 POMO 优势逐项对照；不修改子模块文件。

按原驱动每 1024 个场景组进行配对基线比较，默认 256 个评估种子；仅在均值改善且双侧配对检验 p<0.05 时更新基线。原 `baseline_test` 的墙钟时间上限仍保留，若实际触发则明确终止选模，而非把部分执行当成有效完成结果。评估报告的任务完成比例不是无人艇无碰撞成功率。

未训练策略可能一直选择留在基地。作者 `run_episode` 的评估分支未累计决策次数，因此可能在仿真时间 0 无限循环。新评估入口执行原声明的 300 次决策限制，并限制全阻塞时的事件循环；超过限制保留原生状态与回报，标记 `decision_limit` 或 `event_limit`，不伪造任务完成、不替策略选动作。正常结束且未触及限制的轨迹与原 Worker 相同。

## 推理入口补齐

`evaluate.py --checkpoint` 现在同时接受 `final.pt` 和 `actor.pt`，支持 `--device`、`--threads`。两种格式使用相同原生 Actor，不创建评论家、优化器或百万条经验回放池。HeteroMRTA 的完整检查点、紧凑权重和公开作者权重也有各自明确的加载路径。完整检查点只从可信来源加载。

## 不跨越的任务边界

现在运行的是作者的三艇目标防御：捕获或守住至时限计为防御成功。这不是论文的持续合围，更不是多目标整批完成。论文中的三自由度运动、三至六艇联盟、持续保持、共同截止时刻和真实完成释放仍是后续迁移要求，不能由原生任务替代。

HeteroMRTA 的原生训练与评估已经接通，但尚未迁移到论文任务；此前改变条件序列决策的包装器不再使用。原生学习能力尚未验证充分之前，不加入 Transformer、CEM、Set Transformer 或改进 ALNS，也不以规则补偿掩盖学习失败。

## 本轮实际执行

最新实现与运行范围见 `VALIDATION_NATIVE.json`；此前记录保留在 `VALIDATION.json`。本轮完成 19 项直接算法检查。ARBoids 实际运行 50,010 个环境步，包含完整 50,000 步随机预热及 11 次真实更新；HeteroMRTA 以原生规模采集 8 组、80 条轨迹和 3,111 次决策，进行实际 2048 条完整批量更新，并完成第 6 组到第 8 组的续训。两套算法的完整检查点与导出权重在配对场景中给出相同执行结果。这是运行和实现核对，不是百万步训练完成或原论文成绩复现。
