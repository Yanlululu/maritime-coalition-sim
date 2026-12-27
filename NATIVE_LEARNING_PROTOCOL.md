# 原生学习能力验证：先训练，再决定是否迁移

本轮只验证 `6c91008` 已接通的原生学习代码。`core/`、`mrta/`、作者源码、训练配置、奖励、任务终止和控制规则均不修改。不接回之前删除的安全投影、规则增强、配置优化或调度包装器。

## 本轮实际执行声明

2026-12-27，训练前在各运行目录保存 protocol.json，记录完整配置、源文件哈希、固定停止点和配对场景。本文件在本轮最终训练结果产生之前提交；初始化与参考方法的评估已经执行。

ARBoids 与独立纯 SAC 使用 seed 41，从随机初始化执行到第 55,000 个环境步。保留作者的 50,000 步随机预热、4,096 批量和预热后逐步更新，因此各包含 5,001 次实际学习更新。完整配置中的总预算仍为 1,000,000 步，课程不压缩；55,000 是本轮分段停止点，不代表原作者完整训练预算已完成。两者均不使用行为克隆。ARBoids 使用三个 CPU 线程，纯 SAC 使用一个 CPU 线程。

HeteroMRTA 使用 seed 41、串行原生条件序列决策，每组完整采集十次 POMO 轨迹，本轮执行256组。完整批量为2,048条决策，micro-batch=64只分块累加完整批量的平均损失；不缩小训练批量。本轮声明总组数20,000供后续精确续训使用，不冒称它是作者公开的完整训练预算。原作者 Ray 异步采样驱动继续保留，串行执行不声称逐步复现其异步顺序。

固定评估种子为94,000,000至94,000,099。比较初始化网络、固定停止点的训练网络，以及原生参考：控制任务用Boids，任务分配用公开作者best_model。最终权重不按这些评估成绩挑选。训练内原有周期评估仍保留，并与本轮100个配对场景分开记账。失败、碰撞、超时和达到决策上限的场景全部保留。

## 如何解释结果

`learning_check.py`按场景标识配对，用5,000次配对自助抽样报告平均差和95%区间。只有一个训练种子，区间只描述固定策略在场景间的不确定性，不能代表独立训练种子间的差异。相对初始化改善、超过规则/作者参考、训练收敛和论文任务迁移是不同结论，不能互相替代。成功条件下耗时另报共同成功样本数，不删除失败以改善平均结果。

ARBoids仍是作者目标防御任务，捕获或守住至时限计为防御成功；不是持续合围。HeteroMRTA仍采用异构能力和给定服务时间，其任务完成率不是无人艇无碰撞安全完成率。公开权重在本轮随机场景上有效，也不等于复现作者论文全部实验。

训练后运行`mixture_probe.py`，固定同一Decision参数，分别测量原生自适应权重和预先指定的0、0.25、0.5、0.75、1权重。它是诊断干预，不参与训练，也不根据结果选出一个新规则替换原生算法。权重1的Decision头并不是独立训练的纯SAC。原AdaRes混合路径与直接Boids路径的数值类型不同，因此权重0的结果需实测核对，不能先验宣称逐位相等。

## 运行

```bash
python learning_check.py --algorithm arboids --stop-at 55000 --seed 41 --threads 3 --count 100 --out results/native_learning/arboids_seed41
python learning_check.py --algorithm sac --stop-at 55000 --seed 41 --threads 1 --count 100 --out results/native_learning/sac_seed41
python learning_check.py --algorithm heteromrta --group-budget 20000 --stop-at 256 --seed 41 --threads 1 --micro-batch 64 --count 100 --out results/native_learning/heteromrta_seed41
python mixture_probe.py --checkpoint results/native_learning/arboids_seed41/training/actor.pt --out results/native_learning/mixture_probe --count 100 --threads 1
```

只从可信来源加载完整检查点。后续使用已有`train.py`或`heteromrta.py train`的`--resume`延续最终检查点，不重复50,000步预热。准确运行结果另存实测报告，不能以本文件的计划代替执行凭证。
