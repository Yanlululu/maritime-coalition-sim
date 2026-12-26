# 统一截止时刻的开发批次

进入工程目录后，以下示例使用无学习权重的规则控制、同步中点积分和事件调度。输出目录必须是新目录。

```bash
cd usv_marine_monitoring_base
python -m pip install -r requirements.txt
OUT=$(mktemp -d)
echo "$OUT"
python scripts/run_thesis_batch.py --boats 6 --targets 3 --split dev --index 1 \
  --deadline 210 --dt .05 --out "$OUT/batch"
bash scripts/check_thesis.sh "$OUT/checks"
```

- [场景生成](usv_marine_monitoring_base/env/thesis.py) 只接受开发或训练分区。D 由调用方预先指定，换步长时保持几何与时限不变。
- [控制](usv_marine_monitoring_base/control/course_feedback.py) 让参考环随目标平移。成员变化时重建参考方位，原始动力学、推进器范围与安全投影仍生效。
- [物理执行](usv_marine_monitoring_base/env/world.py) 在指令下达时占用成员。实际满足持续保持要求才释放，释放不改变位置、航向或速度。
- [调度器](usv_marine_monitoring_base/scheduling/dispatch_baseline.py) 使用未校准的运动近似。预测从当前时刻或全员可派遣时刻开始，包含接近时间。没有完整可评价的方案时只下达当前可执行的局部指令并记录降级原因。
- [选解](usv_marine_monitoring_base/scheduling/thesis_selection.py) 搜索按偏差、工期严格排序。最小偏差为零时只选零偏差方案。为正时才在本轮最小偏差加给定容差的范围内选择最短工期。
- 使用 `--strategy random` 可运行有限通用搜索，允许等待三至六艇的完整联盟。使用 `--policy legacy` 可运行先前的连续反馈、旧积分与通用搜索组合。冻结的 v1.2 独立时限协议仍使用原入口。
- `plan.json` 记录初态与配置，`predictions.json` 只记名义估计，`observed.json` 保留实际事件和终局。仅 `safe_success` 表示整批安全完成。`trajectory.npz` 保存步进后的状态、安全投影前后动作和双推进器推力。

开发检查与原始验收分开。程序正确性、闭环表现和研究结论分别报告。
