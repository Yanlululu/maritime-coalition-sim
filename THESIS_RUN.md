# 统一截止时刻的开发批次

在仓库根目录进入仿真工程。以下示例只使用无学习反馈控制、统一任务时钟与开发调度器。输出保留在本地临时目录。

```bash
cd usv_marine_monitoring_base
python -m pip install -r requirements.txt
OUT=$(mktemp -d)
echo "$OUT"
python scripts/run_thesis_batch.py --boats 6 --targets 3 --split dev --index 1 \
  --deadline 210 --dt .05 --out "$OUT/batch"
bash scripts/check_thesis.sh "$OUT/checks"
```

- [场景生成](usv_marine_monitoring_base/env/thesis.py) 只接受开发或训练分区。D 由调用方预先指定，示例取值仅用于演示。对同一来源改用 `--dt .025` 和另一个输出目录可检查数值敏感性。
- [物理仿真](usv_marine_monitoring_base/env/world.py) 按指令占用成员，增援进入有效范围才参与覆盖。中断重计，确认才同步释放。执行结束须检查 `observed.json` 的 `reason`，仅 `safe_success` 表示整批安全完成。
- [开发调度器](usv_marine_monitoring_base/scheduling/thesis_scheduler.py) 使用尚未校准的估计器。条件时间从当前时刻或全员可派遣时刻开始，包含接近时间。没有可评价的完整方案时保留在执任务并标记待命，等下一事件重算。该情形与等待完整成员组不同。
- [选择规则](usv_marine_monitoring_base/scheduling/thesis_selection.py) 在搜索中严格按偏差、工期排序。最小偏差为零时只接受零偏差。为正时在最小偏差加预设容差的范围内优先选最短工期。
- `plan.json` 记录初态与设置，`predictions.json` 只记名义估计，`observed.json` 保留实际事件和终局。`trajectory.npz` 记录步进后的状态、本步安全投影前后动作和双推进器推力，使用 `numpy.load(path, allow_pickle=False)` 读取。

开发检查独立于原有验收。程序执行、闭环稳定性与算法效果分开判断，未达到采样时刻的场景、失败、截尾及无支持的方案应分别报告。
