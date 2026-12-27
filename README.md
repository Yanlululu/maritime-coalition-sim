# 原生基础控制重建

本分支 `rebuild/native-baselines-20261227` 从原作者实现重建基础学习，不加载上一版任务适配代码。旧代码、场景和实验仍保存在分支 `foundation/phase-1-3-20261226`（`0761195`）及原 Releases；main 和历史结果没有改动。

工作树已移除额外的速度增强、提前/切向避让、独立到位匹配、投影安全层、规则待命、配置预测/搜索、调度包装器和全部 GitHub Actions 工作流。原作者 Boids、动力学与碰撞判据属于算法本体，不删除。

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

## 不跨越的任务边界

现在运行的是作者的三艇目标防御：捕获或守住至时限计为防御成功。这不是论文的持续合围，更不是多目标整批完成。论文中的三自由度运动、三至六艇联盟、持续保持、共同截止时刻和真实完成释放仍是后续迁移要求，不能由原生任务替代。

HeteroMRTA 保留完整原始源码，暂不接入此前改变条件序列决策的包装器，不宣称已经在论文任务上训练。原生学习能力尚未验证充分之前，不加入 Transformer、CEM、Set Transformer 或改进 ALNS，也不以规则补偿掩盖学习失败。
