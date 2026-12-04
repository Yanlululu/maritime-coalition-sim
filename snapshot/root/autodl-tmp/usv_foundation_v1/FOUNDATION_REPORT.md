# v1.0-foundation 实测报告

生成时间：2026-12-01T16:34:54.683270+00:00。总门禁：**PASS**。

本报告只汇总提供的真实记录。MISSING 表示证据不足或未执行，FAIL 表示已提供证据不满足要求；二者均不能用于发布通过。

## 验收门禁

| 门禁 | 状态 | 必需 | 证据说明 |
|---|---|---|---|
| evaluation_records | PASS | 是 | Real terminal episode records and evidence files. |
| categorical_partition | PASS | 是 | The five terminal categories are mutually exclusive and exhaustive. |
| physical_holding_duration | PASS | 是 | Benchmark initial states are outside the ring; each confirmation is later than T_hold and includes at least T_hold after assignment. |
| evaluation_provenance | PASS | 是 | Frozen scene identities, evaluation fingerprints and distinct learned checkpoint contents per training role. |
| single_complete_grid | PASS | 是 | Every required method and seed uses the same 100 frozen initial scenes. |
| multi_complete_grid | PASS | 是 | Every required method and seed uses the same 100 frozen initial scenes. |
| zero_constraint_violations | PASS | 是 | All supplied evaluations must have zero scheduling constraint violations. |
| shared_multi_controller | PASS | 是 | Scheduler methods share the same frozen ARBoids controller for a seed. |
| frozen_dataset_manifest | PASS | 是 | All six groups have 100 frozen scene identities. |
| single_ARBoids_per_seed_performance | PASS | 是 | Every seed separately: sizes 3/4 success >= .90 and collision <= .02; sizes 5/6 >= .85 and <= .05. |
| single_ArrivalCost+Fusion_per_seed_performance | PASS | 附加比较 | Every seed separately: sizes 3/4 success >= .90 and collision <= .02; sizes 5/6 >= .85 and <= .05. |
| multi_primary_collision_rates | PASS | 是 | NearestDistance and GenericALNS collision <= .05 in both scales, for every reported controller seed. |
| empirical_training_plateau | PASS | 是 | Three independent fusion seeds, and any claimed independent SAC seeds, need real updates and five final-curriculum validation points demonstrating the declared plateau. |
| ch4_schema_and_real_labels | PASS | 是 | JSON Schema plus semantic real-rollout validation, exact restoration identities, snapshot presence and collection checksum. |
| ch5_schema_and_real_labels | PASS | 是 | JSON Schema plus semantic real-rollout validation, exact restoration identities, snapshot presence and collection checksum. |
| pytest | PASS | 是 | Status comes only from the supplied actual command exit code and existing log. |
| smoke | PASS | 是 | Status comes only from the supplied actual command exit code and existing log. |
| measured_report_figures | PASS | 是 | Training curves and representative trajectories must come from supplied measured logs. |

完整错误、缺失单元和校验依据见 [acceptance_gates.json](results/foundation/report/acceptance_gates.json)。

## 单种子评估

| 规模 | 方法 | seed | n | 安全完成率 | 碰撞率 | 超时 | 成功完工均值 ± SD (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 6_3 | Fixed3Parallel | 41 | 100 | 0.970 | 0.000 | 3 | 157.537 ± 34.145 |
| 6_3 | GenericALNS | 41 | 100 | 1.000 | 0.000 | 0 | 245.110 ± 52.551 |
| 6_3 | NearestDistance | 41 | 100 | 0.980 | 0.000 | 2 | 247.960 ± 55.486 |
| 6_3 | NoReinforcement | 41 | 100 | 0.980 | 0.000 | 2 | 247.960 ± 55.486 |
| 9_4 | Fixed3Parallel | 41 | 100 | 0.980 | 0.000 | 2 | 151.374 ± 30.730 |
| 9_4 | GenericALNS | 41 | 100 | 0.890 | 0.000 | 11 | 301.349 ± 48.838 |
| 9_4 | NearestDistance | 41 | 100 | 0.940 | 0.000 | 6 | 196.917 ± 71.421 |
| 9_4 | NoReinforcement | 41 | 100 | 1.000 | 0.000 | 0 | 176.976 ± 42.878 |
| 3_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | Boids | 41 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | Boids | 73 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | Boids | 109 | 100 | 1.000 | 0.000 | 0 | 23.838 ± 3.306 |
| 3_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 17.921 ± 1.861 |
| 3_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 18.843 ± 1.742 |
| 3_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 20.048 ± 3.328 |
| 4_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | Boids | 41 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | Boids | 73 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | Boids | 109 | 100 | 1.000 | 0.000 | 0 | 23.691 ± 3.187 |
| 4_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 18.145 ± 2.035 |
| 4_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 18.909 ± 1.901 |
| 4_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 20.222 ± 4.001 |
| 5_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | Boids | 41 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | Boids | 73 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | Boids | 109 | 100 | 1.000 | 0.000 | 0 | 21.123 ± 2.832 |
| 5_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 17.058 ± 1.776 |
| 5_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 17.628 ± 1.788 |
| 5_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 19.286 ± 10.218 |
| 6_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | Boids | 41 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | Boids | 73 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | Boids | 109 | 100 | 1.000 | 0.000 | 0 | 21.175 ± 2.510 |
| 6_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 16.958 ± 1.672 |
| 6_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 17.571 ± 1.580 |
| 6_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 18.255 ± 1.733 |

## 互斥终态与实际耗时分解

| 规模/方法/seed | 安全完成% | 队内碰撞% | 跨联盟及空闲艇碰撞% | 艇-目标碰撞% | 超时% | 单目标完成% | 成功时间中位数(s) | 推理均值(ms) | 调度均值(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6_3/Fixed3Parallel/41 | 97.00 | 0.00 | 0.00 | 0.00 | 3.00 | 99.00 | 154.350 | 1.555 | 0.532 |
| 6_3/GenericALNS/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 239.200 | 1.471 | 47.421 |
| 6_3/NearestDistance/41 | 98.00 | 0.00 | 0.00 | 0.00 | 2.00 | 98.67 | 240.300 | 1.479 | 0.798 |
| 6_3/NoReinforcement/41 | 98.00 | 0.00 | 0.00 | 0.00 | 2.00 | 98.67 | 240.300 | 1.446 | 0.743 |
| 9_4/Fixed3Parallel/41 | 98.00 | 0.00 | 0.00 | 0.00 | 2.00 | 99.50 | 147.550 | 1.755 | 0.639 |
| 9_4/GenericALNS/41 | 89.00 | 0.00 | 0.00 | 0.00 | 11.00 | 97.25 | 300.500 | 1.578 | 101.080 |
| 9_4/NearestDistance/41 | 94.00 | 0.00 | 0.00 | 0.00 | 6.00 | 98.50 | 171.050 | 1.752 | 0.909 |
| 9_4/NoReinforcement/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 166.250 | 1.757 | 0.864 |
| 3_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.312 | — |
| 3_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.330 | — |
| 3_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.310 | — |
| 3_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.365 | — |
| 3_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.360 | — |
| 3_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.353 | — |
| 3_1/Boids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.697 | — |
| 3_1/Boids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.697 | — |
| 3_1/Boids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.702 | — |
| 3_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 17.700 | 1.336 | — |
| 3_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 18.775 | 1.312 | — |
| 3_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 19.500 | 1.307 | — |
| 4_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.405 | — |
| 4_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.395 | — |
| 4_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.410 | — |
| 4_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.439 | — |
| 4_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.430 | — |
| 4_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 1.437 | — |
| 4_1/Boids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.699 | — |
| 4_1/Boids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.704 | — |
| 4_1/Boids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.325 | 0.712 | — |
| 4_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 18.225 | 1.403 | — |
| 4_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 18.800 | 1.402 | — |
| 4_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 19.350 | 1.361 | — |
| 5_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.433 | — |
| 5_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.411 | — |
| 5_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.444 | — |
| 5_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.476 | — |
| 5_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.452 | — |
| 5_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 1.487 | — |
| 5_1/Boids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 0.709 | — |
| 5_1/Boids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 0.709 | — |
| 5_1/Boids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 20.650 | 0.706 | — |
| 5_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 17.000 | 1.435 | — |
| 5_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 17.425 | 1.422 | — |
| 5_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 18.025 | 1.375 | — |
| 6_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.459 | — |
| 6_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.436 | — |
| 6_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.441 | — |
| 6_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.494 | — |
| 6_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.489 | — |
| 6_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 1.498 | — |
| 6_1/Boids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 0.719 | — |
| 6_1/Boids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 0.713 | — |
| 6_1/Boids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 21.025 | 0.713 | — |
| 6_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 16.900 | 1.434 | — |
| 6_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 17.500 | 1.421 | — |
| 6_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 18.275 | 1.394 | — |

## 跨种子汇总

| 规模 | 方法 | seed数 | 完成率均值 ± SD | 碰撞率均值 ± SD | 成功平均时间跨种子均值 ± SD(s) | pooled成功时间中位数(s) | pooled完成率 | pooled碰撞率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6_3 | Fixed3Parallel | 1 | 0.970 ± 0.000 | 0.000 ± 0.000 | 157.537 ± 0.000 | 154.350 | 0.970 | 0.000 |
| 6_3 | GenericALNS | 1 | 1.000 ± 0.000 | 0.000 ± 0.000 | 245.110 ± 0.000 | 239.200 | 1.000 | 0.000 |
| 6_3 | NearestDistance | 1 | 0.980 ± 0.000 | 0.000 ± 0.000 | 247.960 ± 0.000 | 240.300 | 0.980 | 0.000 |
| 6_3 | NoReinforcement | 1 | 0.980 ± 0.000 | 0.000 ± 0.000 | 247.960 ± 0.000 | 240.300 | 0.980 | 0.000 |
| 9_4 | Fixed3Parallel | 1 | 0.980 ± 0.000 | 0.000 ± 0.000 | 151.374 ± 0.000 | 147.550 | 0.980 | 0.000 |
| 9_4 | GenericALNS | 1 | 0.890 ± 0.000 | 0.000 ± 0.000 | 301.349 ± 0.000 | 300.500 | 0.890 | 0.000 |
| 9_4 | NearestDistance | 1 | 0.940 ± 0.000 | 0.000 ± 0.000 | 196.917 ± 0.000 | 171.050 | 0.940 | 0.000 |
| 9_4 | NoReinforcement | 1 | 1.000 ± 0.000 | 0.000 ± 0.000 | 176.976 ± 0.000 | 166.250 | 1.000 | 0.000 |
| 3_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.838 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 3_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.838 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 3_1 | Boids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.838 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 3_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 18.937 ± 1.067 | 18.750 | 1.000 | 0.000 |
| 4_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.691 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 4_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.691 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 4_1 | Boids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 23.691 ± 0.000 | 23.325 | 1.000 | 0.000 |
| 4_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 19.092 ± 1.050 | 18.750 | 1.000 | 0.000 |
| 5_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.123 ± 0.000 | 20.650 | 1.000 | 0.000 |
| 5_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.123 ± 0.000 | 20.650 | 1.000 | 0.000 |
| 5_1 | Boids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.123 ± 0.000 | 20.650 | 1.000 | 0.000 |
| 5_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 17.991 ± 1.157 | 17.525 | 1.000 | 0.000 |
| 6_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.175 ± 0.000 | 21.025 | 1.000 | 0.000 |
| 6_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.175 ± 0.000 | 21.025 | 1.000 | 0.000 |
| 6_1 | Boids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 21.175 ± 0.000 | 21.025 | 1.000 | 0.000 |
| 6_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 17.595 ± 0.649 | 17.500 | 1.000 | 0.000 |

ARBoids 自适应融合是主性能门禁，必须每个训练种子分别通过。ArrivalCost+Fusion 的结果独立列出，不用于替换较差的主方法。成功时长只对 safe_success 统计；碰撞和超时保留为单独终态，不填入成功完工时长。

Boids 在不同 trained_seed 下的重复运行是同一确定性规则复跑，不代表三个独立训练。SAC 的角色按实测 controller_role 与训练配置判断：independently_trained_pure_sac 表示另行训练的纯策略；shared_actor_lambda_one_ablation 表示共享 actor 的 λ=1 端点消融。端点消融不能声称进行了独立 SAC 训练或公平独立最优比较。

本次输入的 SAC 角色计数：{"independently_trained_pure_sac": 1200}

## 训练及收敛证据

训练预算耗尽、更新次数增加和一轮高完成率均不能证明收敛。本报告检查五个不同 step 的最终课程验证点，报告成功率、碰撞率、回报和成功完工时间的有限样本稳定性；即使 PASS 也只是经验平台期。训练模仿阶段与真正 SAC 更新分开统计。

| 训练角色 | seed | 物理环境步 | SAC updates | 模仿 updates | 所选权重 | 所选 step | 终止原因 | 五点平台期 |
|---|---|---:|---:|---:|---|---:|---|---|
| ARBoids | 41 | 35000 | 16989 | 2500 | stable_best.pt | 15000 | empirical_plateau_criterion | PASS |
| ARBoids | 73 | 35000 | 16989 | 2500 | stable_best.pt | 25000 | empirical_plateau_criterion | PASS |
| ARBoids | 109 | 35000 | 16989 | 2500 | stable_best.pt | 15000 | empirical_plateau_criterion | PASS |
| SAC | 41 | 80000 | 39489 | 8000 | stable_best.pt | 70000 | empirical_plateau_criterion | PASS |
| SAC | 73 | 45000 | 21989 | 8000 | stable_best.pt | 45000 | empirical_plateau_criterion | PASS |
| SAC | 109 | 50000 | 24489 | 8000 | stable_best.pt | 35000 | empirical_plateau_criterion | PASS |

权重从已满足平台期的最近五个开发点中按安全成功率、碰撞数和成功时间选择。表中 SAC updates 是整次训练实际更新数，所选较早 checkpoint 的更新数和 SHA256 另见评测 manifest；不能将最终训练预算全部归于较早所选权重。

| 开发验证角色/seed | step | 安全完成/回合 | 碰撞 | 成功平均时间(s) | 平均回报 |
|---|---:|---:|---:|---:|---:|
| ARBoids/41 | 5000 | 60/60 | 0 | 22.160 | 25.339 |
| ARBoids/41 | 10000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/41 | 15000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/41 | 20000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/41 | 25000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/41 | 30000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/41 | 35000 | 60/60 | 0 | 22.158 | 25.339 |
| ARBoids/73 | 5000 | 60/60 | 0 | 22.310 | 25.254 |
| ARBoids/73 | 10000 | 60/60 | 0 | 22.307 | 25.254 |
| ARBoids/73 | 15000 | 60/60 | 0 | 22.307 | 25.254 |
| ARBoids/73 | 20000 | 60/60 | 0 | 22.307 | 25.254 |
| ARBoids/73 | 25000 | 60/60 | 0 | 22.306 | 25.254 |
| ARBoids/73 | 30000 | 60/60 | 0 | 22.306 | 25.254 |
| ARBoids/73 | 35000 | 60/60 | 0 | 22.306 | 25.254 |
| ARBoids/109 | 5000 | 60/60 | 0 | 22.153 | 25.204 |
| ARBoids/109 | 10000 | 60/60 | 0 | 22.150 | 25.204 |
| ARBoids/109 | 15000 | 60/60 | 0 | 22.150 | 25.204 |
| ARBoids/109 | 20000 | 60/60 | 0 | 22.150 | 25.204 |
| ARBoids/109 | 25000 | 60/60 | 0 | 22.150 | 25.204 |
| ARBoids/109 | 30000 | 60/60 | 0 | 22.150 | 25.204 |
| ARBoids/109 | 35000 | 60/60 | 0 | 22.153 | 25.204 |
| SAC/41 | 5000 | 0/60 | 2 | — | -13.724 |
| SAC/41 | 10000 | 8/60 | 11 | 150.787 | -13.530 |
| SAC/41 | 15000 | 0/60 | 7 | — | -16.647 |
| SAC/41 | 20000 | 60/60 | 0 | 19.453 | 24.874 |
| SAC/41 | 25000 | 60/60 | 0 | 18.452 | 25.193 |
| SAC/41 | 30000 | 60/60 | 0 | 18.007 | 25.006 |
| SAC/41 | 35000 | 60/60 | 0 | 18.689 | 24.803 |
| SAC/41 | 40000 | 60/60 | 0 | 18.707 | 25.096 |
| SAC/41 | 45000 | 60/60 | 0 | 21.760 | 25.018 |
| SAC/41 | 50000 | 60/60 | 0 | 19.137 | 25.305 |
| SAC/41 | 55000 | 60/60 | 0 | 18.642 | 25.367 |
| SAC/41 | 60000 | 60/60 | 0 | 18.288 | 25.393 |
| SAC/41 | 65000 | 60/60 | 0 | 17.836 | 25.344 |
| SAC/41 | 70000 | 60/60 | 0 | 17.455 | 25.472 |
| SAC/41 | 75000 | 60/60 | 0 | 17.822 | 25.483 |
| SAC/41 | 80000 | 60/60 | 0 | 17.470 | 25.385 |
| SAC/73 | 5000 | 5/60 | 1 | 136.050 | -36.742 |
| SAC/73 | 10000 | 54/60 | 0 | 31.774 | 21.422 |
| SAC/73 | 15000 | 60/60 | 0 | 31.044 | 24.837 |
| SAC/73 | 20000 | 60/60 | 0 | 20.180 | 25.057 |
| SAC/73 | 25000 | 60/60 | 0 | 18.909 | 25.350 |
| SAC/73 | 30000 | 60/60 | 0 | 18.583 | 25.249 |
| SAC/73 | 35000 | 60/60 | 0 | 18.296 | 25.207 |
| SAC/73 | 40000 | 60/60 | 0 | 18.503 | 25.312 |
| SAC/73 | 45000 | 60/60 | 0 | 18.077 | 25.363 |
| SAC/109 | 5000 | 10/60 | 3 | 128.905 | -13.011 |
| SAC/109 | 10000 | 59/60 | 0 | 25.290 | 24.354 |
| SAC/109 | 15000 | 53/60 | 1 | 52.784 | 19.305 |
| SAC/109 | 20000 | 14/60 | 2 | 143.350 | -4.165 |
| SAC/109 | 25000 | 59/60 | 0 | 23.542 | 24.537 |
| SAC/109 | 30000 | 60/60 | 0 | 19.498 | 25.198 |
| SAC/109 | 35000 | 60/60 | 0 | 19.007 | 25.156 |
| SAC/109 | 40000 | 60/60 | 0 | 19.419 | 25.177 |
| SAC/109 | 45000 | 60/60 | 0 | 19.023 | 25.146 |
| SAC/109 | 50000 | 60/60 | 0 | 19.407 | 25.248 |

## 控制器行为核验

| 方法 | episode数 | episode平均学习权重的均值 | 学习权重最大值 | 每回合安全干预均值 |
|---|---:|---:|---:|---:|
| ARBoids | 1200 | 2.2050421511234368e-05 | 6.398558616638184e-05 | 0.000 |
| ArrivalCost+Fusion | 1200 | 2.2050421511234368e-05 | 6.398558616638184e-05 | 0.000 |
| Boids | 1200 | 0.0 | 0.0 | 0.000 |
| SAC | 1200 | 1.0 | 1.0 | 0.028 |

λ 接近零意味着融合行为主要由规则控制贡献。相同成功率或完成时间不能证明 SAC/Adapter 提供增益；本底座保留这个结果，不把融合自动表述为优于 Boids。纯 SAC 表示安全滤波前的任务控制动作来自学习策略，所有方法共享同一动力学安全筛选器。安全干预按筛选器实际计数报告。


[训练与验证曲线 PDF](results/foundation/report/training_curves.pdf)

[代表轨迹、保持时间与覆盖诊断 PDF](results/foundation/report/representative_trajectories.pdf)。选择规则为每个规模/方法的成功时长中位数，再按场景 seed 选择失败案例；页数上限及所选 episode 在 JSON 中记录，不作为总体性能证据。

## 物理模型与参数

采用 [Fossen 官方 Marine Craft Model](https://www.fossen.biz/html/marineCraftModel.html) 的平面动力学结构：Mν̇+C(ν)ν+D(ν)ν=Bτ，地固匀速海流进入运动学。C 为反对称形式，阻尼耗散，双推进器输入限幅。这里是三自由度任务模型。

相对归档 ARBoids WAM-V 源码，保留艇体参数与双推进器接口，但修正了源代码的速度旋转/随机艏摇累积语义，采用标准 C(ν) 与水相对体速度。不能宣称新动力学与归档源码逐位等价；历史 source_check 对旧 marine 实现的核验不能替代本版本证据。显式 Euler 子步只近似连续系统，扫掠监测对应每个线性积分段。

下表是当前源码默认值，实际训练配置和评估场景由输入文件与 SHA256 追溯；不把默认值误写成每次运行的有效配置。

目标速度单位 m/s、转率 rad/s、加速度 m/s²、时间 s、角度 rad；环境 L_agi 同时缩放目标速度/转率/加速度上限。场景中的 agility=1 与 bearing_amplitude 是预留元数据，本版本运动学不使用它们；有效机动参数以下表及 env/targets.py 为准，不能用未接入字段做消融。

| 参数 | 默认值 | 来源 |
|---|---|---|
| dt_sim | 0.05 | env.world.DEFAULT_CONFIG |
| dt_control | 0.2 | env.world.DEFAULT_CONFIG |
| dt_config | 1.0 | env.world.DEFAULT_CONFIG |
| scheduling_period | 12.0 | env.world.DEFAULT_CONFIG |
| horizon | 420.0 | env.world.DEFAULT_CONFIG |
| radius | 16.0 | env.world.DEFAULT_CONFIG |
| r_min | 13.0 | env.world.DEFAULT_CONFIG |
| r_max | 19.0 | env.world.DEFAULT_CONFIG |
| r_safe | 5.0 | env.world.DEFAULT_CONFIG |
| phi_gap_max | 2.792526803190927 | env.world.DEFAULT_CONFIG |
| T_hold | 8.0 | env.world.DEFAULT_CONFIG |
| L_agi | 1.0 | env.world.DEFAULT_CONFIG |
| safety_enabled | True | env.world.DEFAULT_CONFIG |
| safety_margin | 3.0 | env.world.DEFAULT_CONFIG |
| p_min | 0.8 | env.world.DEFAULT_CONFIG |
| M diagonal | [380.0, 400.0, 1430.0] | env.dynamics |
| linear drag | [100.0, 100.0, 980.0] | env.dynamics |
| quadratic drag | [150.0, 150.0, 950.0] | env.dynamics |
| half beam (m) | 1.25 | env.dynamics |
| individual thrust bounds (N) | [-500.0, 1000.0] | env.dynamics |
| ego features | 27 | control.constants |
| neighbor features | 7 | control.constants |
| Boids features | 8 | control.constants |
| maximum same-coalition neighbors | 5 | control.constants |
| policy/critic hidden width | 512 | control.constants |
| velocity probe (s) | 4 × 0.1 = 0.4 | env.safety fixed screening constants |
| half-space projection passes | 3 | env.safety fixed screening constants |
| nearby projection radius (m) | 24.0 | env.safety fixed screening constants |
| USV / target separation gains (1/s) | [0.55, 0.6] | env.safety fixed screening constants |
| close dynamics screening (s) | 8 × 0.1 = 0.8 | env.safety fixed screening constants |
| predicted clearance margin (m) | 0.6 | env.safety fixed screening constants |
| frozen target max_speed | [0.2641218888839765, 0.9493609010648806] | minimum/maximum across actual supplied frozen JSONs |
| frozen target max_turn_rate | [0.03401580809345667, 0.12] | minimum/maximum across actual supplied frozen JSONs |
| frozen target acceleration_max | [0.16, 0.4] | minimum/maximum across actual supplied frozen JSONs |
| frozen target cruise_speed | [0.17412318431631604, 0.7956773093793306] | minimum/maximum across actual supplied frozen JSONs |
| frozen target deadline | [360.06473624934415, 479.96931304596785] | minimum/maximum across actual supplied frozen JSONs |
| frozen target rho_target | [25.0, 25.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target response_time | [1.8, 1.8] | minimum/maximum across actual supplied frozen JSONs |
| frozen target apf_gain | [0.75, 0.75] | minimum/maximum across actual supplied frozen JSONs |
| frozen target sine_frequency | [0.015013919487789887, 0.03499286351766434] | minimum/maximum across actual supplied frozen JSONs |
| frozen target phase | [-3.1376473194085874, 3.13574141096196] | minimum/maximum across actual supplied frozen JSONs |
| frozen target cruise_heading | [-3.1268566494283525, 3.138476267789528] | minimum/maximum across actual supplied frozen JSONs |
| frozen target turn_sign | [-1.0, 1.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target modes | ['apf', 'bearing', 'circle', 'linear', 'sine'] | actual supplied frozen JSONs |
| frozen current speed (m/s) | [7.065020399137368e-05, 0.05971593818795489] | actual supplied frozen JSONs |

## 模块映射与保留边界

| 功能 | 当前入口 | 边界 |
|---|---|---|
| 统一物理时钟与 FSM | env/world.py | 只有 World.step 推进物理；分配与释放不传送艇体。 |
| 三自由度模型与扫掠覆盖 | env/dynamics.py; env/geometry.py | 连续保持必须满足有效数量、环带和最大角隙；失败立即清零。 |
| 全局安全 | env/safety.py | 包括空闲艇、跨联盟和全部目标；经验性有限视野投影，不是可行域或零碰撞定理。 |
| 原低层结构 | control/sac.py | 保留 MOE、Gaussian Decision、Adapter、联合动作 twin-Q、SAC；观测/奖励按新任务重写。 |
| ARBoids Mean Observation Embedding | control/sac.py:MeanObservationEmbedding | ego、Boids、邻居均值三分支；邻居掩码支持 3–6 艇。 |
| ARBoids Decision / Adapter / Critic | control/sac.py | 高斯连续动作、动作条件融合权重、训练期权重噪声及联合动作双 Q；隐藏层宽度 512。 |
| ARBoids Boids / curriculum | control/guidance.py; control/train.py | 分离、对齐、聚合、参考方位与目标速度前馈；目标机动倍率课程。 |
| 融合、匹配与物理 rollout | control/controller.py; control/matching.py; control/rollout.py | 真实积分比较配置；未实现 Transformer/CEM 创新。 |
| 事件调度与四基线 | scheduling/engine.py; scheduling/baselines.py; scheduling/alns.py | 启动/释放/周期/风险事件；对全部未启动目标搜索并实际执行就绪联盟。GenericALNS 是单算子对的通用 LNS 骨架，仅随机移除/贪心修复，没有学习或自适应算子权重。 |
| 解析调度估计 | scheduling/model_core.py | 未校准的 planning surrogate；绝不写入物理完成标签或推进时钟。 |
| HeteroMRTA Attention / REINFORCE / CFM 历史适配 | baselines/archived_rl_scheduler/legacy_marine/attention.py; scheduler.py; upper_train.py; upper.pt | 只读参考归档；不再训练、不再适配 CFM。原始完整源码另保留于 refs/HeteroMRTA。 |

## 数据 Schema 与重放

Ch4 `usv-ch4-rollout-v1` 保存原状态、候选 π/λ、真实有限视野 rollout J、分项成本、可行性及前后状态身份。Ch5 `usv-ch5-efficacy-v1` 保存任务阶段、成员变化、真实未来确认/剩余时长或删失结果。两者均需要 JSON Schema 与语义校验，不能用解析效能填标签。快照包含六维艇状态、目标状态、时钟、FSM、保持计时、配置、RNG 和安全滤波状态。

评估 episode 为 `usv-foundation-evaluation-v1`；配套 NPZ 保存 time/state/target_pos/target_vel/assignments/hold/gaps/valid_counts/confirmed。`confirmation_checks` 区分 started_at、actual_completion_time 和 hold_required；τ 表示连续保持要求，不能改称预计到达时间。

## 已知边界与后续研究

冻结场景用于本阶段工程调参及回归，不能再称 untouched test。未来创新方法需要重新冻结的 fresh holdout，并保留训练、开发和最终评测分离。目标 APF 依赖艇的位置，同一初始场景下不同策略的内生目标轨迹可不同。

当前基准针对可达、初始安全且有观测空间的水域态势；没有海浪、风浪随机载荷或传感误差。目标完成时由外部接管、停留在完成位置并继续作为障碍。持续条件按每个 dt_sim 线性积分段检测，确认时间量化到积分边界，延迟不超过 dt_sim。安全率只针对该有限基准分布，不能外推为真实海试保证。

训练允许先以真实 Boids 闭环动作作模仿初始化，日志单独计数，进入 SAC 后没有教师损失。学习早期退化、预算延长与保守诊断的记录均保存在发布实验档案；最后选择只依据开发集，未按冻结测试场景逐场挑选权重。

未实现后续两个创新方向：Transformer/CEM 配置学习，以及 Set Transformer 效能模型/三类自定义 ALNS 算子。当前规则和通用 ALNS 是工程基线。经验平台期、有限批次高成功率和安全滤波均不构成最优性或全局安全证明。

## 复现与校验

实际输入路径、命令、日志摘要及 SHA256 见下列文件。生成器不会补跑或臆测任何检查。

- [完整机器可读报告](results/foundation/report/report.json)
- [门禁 JSON](results/foundation/report/acceptance_gates.json)
- [SHA256 清单](results/foundation/report/checksums.json)
- [SHA256 文本](results/foundation/report/checksums.sha256)

```bash
python -X utf8 scripts/build_foundation_report.py --evaluation /root/autodl-tmp/usv_foundation_v1/results/foundation/single_fusion --evaluation /root/autodl-tmp/usv_foundation_v1/results/foundation/single_sac_seed41 --evaluation /root/autodl-tmp/usv_foundation_v1/results/foundation/single_sac_seed73 --evaluation /root/autodl-tmp/usv_foundation_v1/results/foundation/single_sac_seed109 --evaluation /root/autodl-tmp/usv_foundation_v1/results/foundation/multi --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training/fusion_seed_41 --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training/fusion_seed_73 --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training/fusion_seed_109 --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training_sac/sac_seed_41 --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training_sac/sac_seed_73 --training /root/autodl-tmp/usv_foundation_v1/results/foundation/training_sac/sac_seed_109 --ch4 /root/autodl-tmp/usv_foundation_v1/results/foundation/ch4 --ch5 /root/autodl-tmp/usv_foundation_v1/results/foundation/ch5 --checks /root/autodl-tmp/usv_foundation_v1/results/foundation/checks_final/actual_checks.json --out /root/autodl-tmp/usv_foundation_v1/results/foundation/report --hash-all-evidence --fail-on-incomplete
```
