# v1.1-foundation 实测报告

生成时间：2026-12-01T19:54:37.219283+00:00。总门禁：**PASS**。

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
| shared_multi_controller | PASS | 是 | Scheduler methods share the same frozen ARBoids controller and compatible dev-only calibration for a seed. |
| frozen_dataset_manifest | PASS | 是 | All six groups have 100 frozen scene identities. |
| single_ARBoids_per_seed_performance | PASS | 是 | Every seed separately: size 3/4/5/6 success >= .80/.85/.88/.88, collision <= .03/.03/.05/.05 (v1.1 thresholds). |
| single_ArrivalCost+Fusion_per_seed_performance | PASS | 附加比较 | Every seed separately: size 3/4/5/6 success >= .80/.85/.88/.88, collision <= .03/.03/.05/.05 (v1.1 thresholds). |
| multi_primary_collision_rates | PASS | 是 | NearestDistance and GenericALNS collision <= .05 in both scales, for every reported controller seed. |
| empirical_training_plateau | PASS | 是 | Three independent fusion seeds, and any claimed independent SAC seeds, need real updates and five final-curriculum validation points demonstrating the declared plateau. |
| ch4_schema_and_real_labels | PASS | 是 | JSON Schema plus semantic real-rollout validation, exact restoration identities, snapshot presence and collection checksum. |
| ch5_schema_and_real_labels | PASS | 是 | JSON Schema plus semantic real-rollout validation, exact restoration identities, snapshot presence and collection checksum. |
| pytest | PASS | 是 | Status comes only from the supplied actual command exit code and existing log. |
| smoke | PASS | 是 | Status comes only from the supplied actual command exit code and existing log. |
| no_dead_scenario_parameters | PASS | 是 | Measured target-parameter sensitivities, consumed-field contract, rejected unknown fields and independently frozen dev/eval scenes. |
| nontrivial_difficulty_and_capability_gradient | PASS | 是 | Boids 3/1 success in [.55,.85]; high-tier 5/6 improves >=5 percentage points or >=10% time without lower success. |
| fusion_weight_non_collapse | PASS | 是 | Each fusion seed has active-vessel episode-mean lambda in [.15,.85], nonconstant state-dependent weights, and observed common safety interventions. |
| baseline_statistical_separation | PASS | 是 | No two method success/time summaries coincide at any scale; fusion improves >=3 percentage points or has positive paired safe-time 95% CI with preserved safety. |
| control_safety_and_performance | PASS | 是 | Every fusion seed meets 80/85/88/88% success and 3/3/5/5% collision ceilings; both learned roles show a measured rise followed by their separately checked plateau. |
| multi_target_3seed_and_reinforcement_activity | PASS | 是 | All four schedulers × two groups × every fusion seed × 100 scenarios, meaningful reinforcement, calibrated planning and actual adaptive ALNS histories. |
| data_volume_and_informativeness | PASS | 是 | At least 10,000 informative real configuration futures and 2,000 balanced task futures; no label fabrication or outcome-based deletion. |
| release_evidence_integrity | PASS | 是 | Read-only verification of every measured trajectory, physical clock, learned-controller identity, safety call and reinforcement transition. |
| measured_report_figures | PASS | 是 | Training curves and representative trajectories must come from supplied measured logs. |

完整错误、缺失单元和校验依据见 [acceptance_gates.json](acceptance_gates.json)。

## 单种子评估

| 规模 | 方法 | seed | n | 安全完成率 | 碰撞率 | 超时 | 成功完工均值 ± SD (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 6_3 | Fixed3Parallel | 41 | 100 | 0.990 | 0.010 | 0 | 97.284 ± 26.089 |
| 6_3 | Fixed3Parallel | 73 | 100 | 0.990 | 0.010 | 0 | 93.612 ± 24.039 |
| 6_3 | Fixed3Parallel | 109 | 100 | 1.000 | 0.000 | 0 | 91.533 ± 31.687 |
| 6_3 | GenericALNS | 41 | 100 | 1.000 | 0.000 | 0 | 97.198 ± 26.219 |
| 6_3 | GenericALNS | 73 | 100 | 1.000 | 0.000 | 0 | 94.085 ± 22.709 |
| 6_3 | GenericALNS | 109 | 100 | 1.000 | 0.000 | 0 | 88.861 ± 25.090 |
| 6_3 | NearestDistance | 41 | 100 | 0.910 | 0.010 | 8 | 133.145 ± 48.451 |
| 6_3 | NearestDistance | 73 | 100 | 0.980 | 0.000 | 2 | 131.648 ± 47.356 |
| 6_3 | NearestDistance | 109 | 100 | 0.950 | 0.000 | 5 | 124.412 ± 47.856 |
| 6_3 | NoReinforcement | 41 | 100 | 0.990 | 0.010 | 0 | 97.284 ± 26.089 |
| 6_3 | NoReinforcement | 73 | 100 | 0.990 | 0.010 | 0 | 93.612 ± 24.039 |
| 6_3 | NoReinforcement | 109 | 100 | 1.000 | 0.000 | 0 | 91.533 ± 31.687 |
| 9_4 | Fixed3Parallel | 41 | 100 | 0.990 | 0.000 | 1 | 98.112 ± 30.277 |
| 9_4 | Fixed3Parallel | 73 | 100 | 0.990 | 0.000 | 1 | 99.749 ± 30.876 |
| 9_4 | Fixed3Parallel | 109 | 100 | 0.960 | 0.000 | 4 | 83.983 ± 20.562 |
| 9_4 | GenericALNS | 41 | 100 | 1.000 | 0.000 | 0 | 96.591 ± 33.221 |
| 9_4 | GenericALNS | 73 | 100 | 0.980 | 0.000 | 2 | 96.656 ± 28.689 |
| 9_4 | GenericALNS | 109 | 100 | 0.990 | 0.000 | 1 | 94.338 ± 35.949 |
| 9_4 | NearestDistance | 41 | 100 | 0.950 | 0.010 | 4 | 116.413 ± 31.863 |
| 9_4 | NearestDistance | 73 | 100 | 1.000 | 0.000 | 0 | 113.914 ± 33.196 |
| 9_4 | NearestDistance | 109 | 100 | 0.990 | 0.000 | 1 | 109.655 ± 37.469 |
| 9_4 | NoReinforcement | 41 | 100 | 0.990 | 0.000 | 1 | 98.112 ± 30.277 |
| 9_4 | NoReinforcement | 73 | 100 | 0.990 | 0.000 | 1 | 99.749 ± 30.876 |
| 9_4 | NoReinforcement | 109 | 100 | 0.960 | 0.000 | 4 | 83.983 ± 20.562 |
| 3_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 29.361 ± 8.049 |
| 3_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 28.887 ± 6.698 |
| 3_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 27.420 ± 7.132 |
| 3_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 29.309 ± 8.073 |
| 3_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 28.831 ± 6.718 |
| 3_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 27.385 ± 7.142 |
| 3_1 | Boids | 41 | 100 | 0.730 | 0.000 | 27 | 37.850 ± 18.790 |
| 3_1 | Boids | 73 | 100 | 0.730 | 0.000 | 27 | 37.850 ± 18.790 |
| 3_1 | Boids | 109 | 100 | 0.730 | 0.000 | 27 | 37.850 ± 18.790 |
| 3_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 30.003 ± 7.140 |
| 3_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 26.892 ± 7.340 |
| 3_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 26.674 ± 7.123 |
| 4_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 30.317 ± 12.450 |
| 4_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 28.978 ± 6.227 |
| 4_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 27.965 ± 7.937 |
| 4_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 30.317 ± 12.420 |
| 4_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 29.592 ± 6.631 |
| 4_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 28.522 ± 7.913 |
| 4_1 | Boids | 41 | 100 | 0.740 | 0.000 | 26 | 38.649 ± 16.835 |
| 4_1 | Boids | 73 | 100 | 0.740 | 0.000 | 26 | 38.649 ± 16.835 |
| 4_1 | Boids | 109 | 100 | 0.740 | 0.000 | 26 | 38.649 ± 16.835 |
| 4_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 30.183 ± 9.453 |
| 4_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 28.209 ± 9.466 |
| 4_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 26.629 ± 6.523 |
| 5_1 | ARBoids | 41 | 100 | 0.990 | 0.000 | 1 | 28.880 ± 10.104 |
| 5_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 28.364 ± 7.882 |
| 5_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 27.931 ± 12.012 |
| 5_1 | ArrivalCost+Fusion | 41 | 100 | 0.990 | 0.000 | 1 | 30.306 ± 14.919 |
| 5_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 29.293 ± 8.985 |
| 5_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 27.860 ± 9.418 |
| 5_1 | Boids | 41 | 100 | 0.750 | 0.000 | 25 | 37.532 ± 20.201 |
| 5_1 | Boids | 73 | 100 | 0.750 | 0.000 | 25 | 37.532 ± 20.201 |
| 5_1 | Boids | 109 | 100 | 0.750 | 0.000 | 25 | 37.532 ± 20.201 |
| 5_1 | SAC | 41 | 100 | 0.990 | 0.000 | 1 | 28.357 ± 7.415 |
| 5_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 28.463 ± 12.243 |
| 5_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 27.099 ± 9.316 |
| 6_1 | ARBoids | 41 | 100 | 1.000 | 0.000 | 0 | 29.939 ± 10.964 |
| 6_1 | ARBoids | 73 | 100 | 1.000 | 0.000 | 0 | 28.219 ± 6.147 |
| 6_1 | ARBoids | 109 | 100 | 1.000 | 0.000 | 0 | 27.651 ± 10.221 |
| 6_1 | ArrivalCost+Fusion | 41 | 100 | 1.000 | 0.000 | 0 | 29.951 ± 10.133 |
| 6_1 | ArrivalCost+Fusion | 73 | 100 | 1.000 | 0.000 | 0 | 30.105 ± 11.217 |
| 6_1 | ArrivalCost+Fusion | 109 | 100 | 1.000 | 0.000 | 0 | 28.164 ± 11.537 |
| 6_1 | Boids | 41 | 100 | 0.770 | 0.000 | 23 | 37.073 ± 17.383 |
| 6_1 | Boids | 73 | 100 | 0.770 | 0.000 | 23 | 37.073 ± 17.383 |
| 6_1 | Boids | 109 | 100 | 0.770 | 0.000 | 23 | 37.073 ± 17.383 |
| 6_1 | SAC | 41 | 100 | 1.000 | 0.000 | 0 | 30.372 ± 11.427 |
| 6_1 | SAC | 73 | 100 | 1.000 | 0.000 | 0 | 33.112 ± 24.279 |
| 6_1 | SAC | 109 | 100 | 1.000 | 0.000 | 0 | 26.566 ± 8.301 |

## 互斥终态与实际耗时分解

| 规模/方法/seed | 安全完成% | 队内碰撞% | 跨联盟及空闲艇碰撞% | 艇-目标碰撞% | 超时% | 单目标完成% | 成功时间中位数(s) | 推理均值(ms) | 调度均值(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6_3/Fixed3Parallel/41 | 99.00 | 0.00 | 0.00 | 1.00 | 0.00 | 99.67 | 89.700 | 1.697 | 0.635 |
| 6_3/Fixed3Parallel/73 | 99.00 | 0.00 | 0.00 | 1.00 | 0.00 | 99.67 | 88.950 | 1.709 | 0.639 |
| 6_3/Fixed3Parallel/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 82.400 | 1.700 | 0.625 |
| 6_3/GenericALNS/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 91.450 | 1.690 | 121.458 |
| 6_3/GenericALNS/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 89.675 | 1.705 | 123.494 |
| 6_3/GenericALNS/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 84.125 | 1.693 | 117.830 |
| 6_3/NearestDistance/41 | 91.00 | 0.00 | 0.00 | 1.00 | 8.00 | 96.00 | 118.950 | 1.683 | 0.768 |
| 6_3/NearestDistance/73 | 98.00 | 0.00 | 0.00 | 0.00 | 2.00 | 99.33 | 120.625 | 1.654 | 0.776 |
| 6_3/NearestDistance/109 | 95.00 | 0.00 | 0.00 | 0.00 | 5.00 | 98.33 | 110.000 | 1.663 | 0.744 |
| 6_3/NoReinforcement/41 | 99.00 | 0.00 | 0.00 | 1.00 | 0.00 | 99.67 | 89.700 | 1.708 | 0.654 |
| 6_3/NoReinforcement/73 | 99.00 | 0.00 | 0.00 | 1.00 | 0.00 | 99.67 | 88.950 | 1.687 | 0.666 |
| 6_3/NoReinforcement/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 82.400 | 1.691 | 0.645 |
| 9_4/Fixed3Parallel/41 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 89.800 | 1.910 | 0.772 |
| 9_4/Fixed3Parallel/73 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 91.250 | 1.915 | 0.845 |
| 9_4/Fixed3Parallel/109 | 96.00 | 0.00 | 0.00 | 0.00 | 4.00 | 99.00 | 78.025 | 1.928 | 0.822 |
| 9_4/GenericALNS/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 89.950 | 1.904 | 186.856 |
| 9_4/GenericALNS/73 | 98.00 | 0.00 | 0.00 | 0.00 | 2.00 | 99.50 | 92.600 | 1.926 | 190.880 |
| 9_4/GenericALNS/109 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 81.950 | 1.923 | 184.699 |
| 9_4/NearestDistance/41 | 95.00 | 0.00 | 0.00 | 1.00 | 4.00 | 98.75 | 112.400 | 1.911 | 0.974 |
| 9_4/NearestDistance/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 110.100 | 1.935 | 1.034 |
| 9_4/NearestDistance/109 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 94.950 | 1.931 | 0.966 |
| 9_4/NoReinforcement/41 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 89.800 | 1.924 | 0.802 |
| 9_4/NoReinforcement/73 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.75 | 91.250 | 1.905 | 0.792 |
| 9_4/NoReinforcement/109 | 96.00 | 0.00 | 0.00 | 0.00 | 4.00 | 99.00 | 78.025 | 1.914 | 0.855 |
| 3_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.200 | 1.442 | — |
| 3_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.925 | 1.433 | — |
| 3_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.300 | 1.445 | — |
| 3_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.025 | 1.476 | — |
| 3_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.850 | 1.505 | — |
| 3_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.300 | 1.506 | — |
| 3_1/Boids/41 | 73.00 | 0.00 | 0.00 | 0.00 | 27.00 | 73.00 | 32.400 | 0.702 | — |
| 3_1/Boids/73 | 73.00 | 0.00 | 0.00 | 0.00 | 27.00 | 73.00 | 32.400 | 0.697 | — |
| 3_1/Boids/109 | 73.00 | 0.00 | 0.00 | 0.00 | 27.00 | 73.00 | 32.400 | 0.698 | — |
| 3_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.150 | 1.270 | — |
| 3_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.025 | 1.272 | — |
| 3_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.950 | 1.274 | — |
| 4_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.025 | 1.500 | — |
| 4_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.225 | 1.514 | — |
| 4_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 26.150 | 1.549 | — |
| 4_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.100 | 1.544 | — |
| 4_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.500 | 1.560 | — |
| 4_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 26.425 | 1.598 | — |
| 4_1/Boids/41 | 74.00 | 0.00 | 0.00 | 0.00 | 26.00 | 74.00 | 33.450 | 0.710 | — |
| 4_1/Boids/73 | 74.00 | 0.00 | 0.00 | 0.00 | 26.00 | 74.00 | 33.450 | 0.701 | — |
| 4_1/Boids/109 | 74.00 | 0.00 | 0.00 | 0.00 | 26.00 | 74.00 | 33.450 | 0.703 | — |
| 4_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 28.000 | 1.345 | — |
| 4_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.475 | 1.349 | — |
| 4_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.300 | 1.350 | — |
| 5_1/ARBoids/41 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.00 | 26.400 | 1.545 | — |
| 5_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.950 | 1.548 | — |
| 5_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.700 | 1.553 | — |
| 5_1/ArrivalCost+Fusion/41 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.00 | 26.350 | 1.561 | — |
| 5_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.475 | 1.581 | — |
| 5_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 25.025 | 1.624 | — |
| 5_1/Boids/41 | 75.00 | 0.00 | 0.00 | 0.00 | 25.00 | 75.00 | 30.600 | 0.713 | — |
| 5_1/Boids/73 | 75.00 | 0.00 | 0.00 | 0.00 | 25.00 | 75.00 | 30.600 | 0.716 | — |
| 5_1/Boids/109 | 75.00 | 0.00 | 0.00 | 0.00 | 25.00 | 75.00 | 30.600 | 0.712 | — |
| 5_1/SAC/41 | 99.00 | 0.00 | 0.00 | 0.00 | 1.00 | 99.00 | 26.350 | 1.355 | — |
| 5_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.225 | 1.366 | — |
| 5_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.375 | 1.369 | — |
| 6_1/ARBoids/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 26.700 | 1.549 | — |
| 6_1/ARBoids/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 26.400 | 1.581 | — |
| 6_1/ARBoids/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.300 | 1.579 | — |
| 6_1/ArrivalCost+Fusion/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.075 | 1.601 | — |
| 6_1/ArrivalCost+Fusion/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 27.775 | 1.661 | — |
| 6_1/ArrivalCost+Fusion/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.950 | 1.656 | — |
| 6_1/Boids/41 | 77.00 | 0.00 | 0.00 | 0.00 | 23.00 | 77.00 | 30.950 | 0.710 | — |
| 6_1/Boids/73 | 77.00 | 0.00 | 0.00 | 0.00 | 23.00 | 77.00 | 30.950 | 0.718 | — |
| 6_1/Boids/109 | 77.00 | 0.00 | 0.00 | 0.00 | 23.00 | 77.00 | 30.950 | 0.708 | — |
| 6_1/SAC/41 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 26.600 | 1.388 | — |
| 6_1/SAC/73 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 24.375 | 1.398 | — |
| 6_1/SAC/109 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 23.575 | 1.388 | — |

## 跨种子汇总

| 规模 | 方法 | seed数 | 完成率均值 ± SD | 碰撞率均值 ± SD | 成功平均时间跨种子均值 ± SD(s) | pooled成功时间中位数(s) | pooled完成率 | pooled碰撞率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6_3 | Fixed3Parallel | 3 | 0.993 ± 0.006 | 0.007 ± 0.006 | 94.143 ± 2.912 | 87.425 | 0.993 | 0.007 |
| 6_3 | GenericALNS | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 93.381 ± 4.212 | 88.400 | 1.000 | 0.000 |
| 6_3 | NearestDistance | 3 | 0.947 ± 0.035 | 0.003 ± 0.006 | 129.735 ± 4.670 | 118.375 | 0.947 | 0.003 |
| 6_3 | NoReinforcement | 3 | 0.993 ± 0.006 | 0.007 ± 0.006 | 94.143 ± 2.912 | 87.425 | 0.993 | 0.007 |
| 9_4 | Fixed3Parallel | 3 | 0.980 ± 0.017 | 0.000 ± 0.000 | 93.948 ± 8.669 | 86.650 | 0.980 | 0.000 |
| 9_4 | GenericALNS | 3 | 0.990 ± 0.010 | 0.000 ± 0.000 | 95.862 ± 1.320 | 87.250 | 0.990 | 0.000 |
| 9_4 | NearestDistance | 3 | 0.980 ± 0.026 | 0.003 ± 0.006 | 113.327 ± 3.417 | 107.275 | 0.980 | 0.003 |
| 9_4 | NoReinforcement | 3 | 0.980 ± 0.017 | 0.000 ± 0.000 | 93.948 ± 8.669 | 86.650 | 0.980 | 0.000 |
| 3_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 28.556 ± 1.012 | 26.525 | 1.000 | 0.000 |
| 3_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 28.509 ± 1.002 | 26.450 | 1.000 | 0.000 |
| 3_1 | Boids | 3 | 0.730 ± 0.000 | 0.000 ± 0.000 | 37.850 ± 0.000 | 32.400 | 0.730 | 0.000 |
| 3_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 27.857 ± 1.862 | 26.225 | 1.000 | 0.000 |
| 4_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 29.087 ± 1.180 | 27.575 | 1.000 | 0.000 |
| 4_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 29.477 ± 0.903 | 27.850 | 1.000 | 0.000 |
| 4_1 | Boids | 3 | 0.740 ± 0.000 | 0.000 ± 0.000 | 38.649 ± 0.000 | 33.450 | 0.740 | 0.000 |
| 4_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 28.341 ± 1.781 | 26.225 | 1.000 | 0.000 |
| 5_1 | ARBoids | 3 | 0.997 ± 0.006 | 0.000 ± 0.000 | 28.392 ± 0.475 | 25.750 | 0.997 | 0.000 |
| 5_1 | ArrivalCost+Fusion | 3 | 0.997 ± 0.006 | 0.000 ± 0.000 | 29.153 ± 1.229 | 26.150 | 0.997 | 0.000 |
| 5_1 | Boids | 3 | 0.750 ± 0.000 | 0.000 ± 0.000 | 37.532 ± 0.000 | 30.600 | 0.750 | 0.000 |
| 5_1 | SAC | 3 | 0.997 ± 0.006 | 0.000 ± 0.000 | 27.973 ± 0.759 | 25.300 | 0.997 | 0.000 |
| 6_1 | ARBoids | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 28.603 ± 1.191 | 25.925 | 1.000 | 0.000 |
| 6_1 | ArrivalCost+Fusion | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 29.407 ± 1.079 | 26.575 | 1.000 | 0.000 |
| 6_1 | Boids | 3 | 0.770 ± 0.000 | 0.000 ± 0.000 | 37.073 ± 0.000 | 30.950 | 0.770 | 0.000 |
| 6_1 | SAC | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 30.017 ± 3.287 | 25.000 | 1.000 | 0.000 |

## 实际增援与联盟规模

| 规模/调度/seed | 增援事件 | 增援艇数 | 活跃联盟规模均值 | 3/4/5/6 艇联盟累计时间(s) |
|---|---:|---:|---:|---|
| 6_3/Fixed3Parallel/41 | 0 | 0 | 3.000 | 14804.0/0.0/0.0/0.0 |
| 6_3/Fixed3Parallel/73 | 0 | 0 | 3.000 | 14200.1/0.0/0.0/0.0 |
| 6_3/Fixed3Parallel/109 | 0 | 0 | 3.000 | 13621.2/0.0/0.0/0.0 |
| 6_3/GenericALNS/41 | 2 | 2 | 3.101 | 13529.6/110.7/56.6/447.9 |
| 6_3/GenericALNS/73 | 3 | 3 | 3.088 | 13404.5/118.4/27.9/361.0 |
| 6_3/GenericALNS/109 | 6 | 6 | 3.094 | 12434.8/109.4/70.3/310.1 |
| 6_3/NearestDistance/41 | 288 | 355 | 3.972 | 11790.7/78.5/185.7/6568.4 |
| 6_3/NearestDistance/73 | 303 | 374 | 3.920 | 11413.0/349.5/391.8/5381.4 |
| 6_3/NearestDistance/109 | 291 | 362 | 3.981 | 10493.7/67.3/384.0/5803.2 |
| 6_3/NoReinforcement/41 | 0 | 0 | 3.000 | 14804.0/0.0/0.0/0.0 |
| 6_3/NoReinforcement/73 | 0 | 0 | 3.000 | 14200.1/0.0/0.0/0.0 |
| 6_3/NoReinforcement/109 | 0 | 0 | 3.000 | 13621.2/0.0/0.0/0.0 |
| 9_4/Fixed3Parallel/41 | 0 | 0 | 3.000 | 20037.8/0.0/0.0/0.0 |
| 9_4/Fixed3Parallel/73 | 0 | 0 | 3.000 | 20312.1/0.0/0.0/0.0 |
| 9_4/Fixed3Parallel/109 | 0 | 0 | 3.000 | 18366.4/0.0/0.0/0.0 |
| 9_4/GenericALNS/41 | 15 | 16 | 3.146 | 17509.5/633.2/241.8/528.8 |
| 9_4/GenericALNS/73 | 12 | 14 | 3.137 | 17648.9/504.9/188.5/576.5 |
| 9_4/GenericALNS/109 | 11 | 12 | 3.125 | 16991.2/413.0/406.0/470.2 |
| 9_4/NearestDistance/41 | 383 | 451 | 3.801 | 15948.1/819.5/964.9/5896.8 |
| 9_4/NearestDistance/73 | 381 | 439 | 3.801 | 15355.0/611.1/732.1/5679.3 |
| 9_4/NearestDistance/109 | 359 | 407 | 3.850 | 14155.9/681.4/770.2/5824.3 |
| 9_4/NoReinforcement/41 | 0 | 0 | 3.000 | 20037.8/0.0/0.0/0.0 |
| 9_4/NoReinforcement/73 | 0 | 0 | 3.000 | 20312.1/0.0/0.0/0.0 |
| 9_4/NoReinforcement/109 | 0 | 0 | 3.000 | 18366.4/0.0/0.0/0.0 |

逐场景、逐种子终态与物理结束时间完全重合的调度对照：[{"group": "6_3", "methods": ["Fixed3Parallel", "NoReinforcement"], "paired_episodes": 300}, {"group": "9_4", "methods": ["Fixed3Parallel", "NoReinforcement"], "paired_episodes": 300}]。这些行如实保留，但不能算作两个不同执行行为的证据；NoReinforcement 与 Fixed3Parallel 在采用相同三艇初始分配、且都不增援时可产生这一结果。没有人为扰动结果来制造区分。

ARBoids 自适应融合是主性能门禁，必须每个训练种子分别通过。ArrivalCost+Fusion 的结果独立列出，不用于替换较差的主方法。成功时长只对 safe_success 统计；碰撞和超时保留为单独终态，不填入成功完工时长。

Boids 在不同 trained_seed 下的重复运行是同一确定性规则复跑，不代表三个独立训练。SAC 的角色按实测 controller_role 与训练配置判断：independently_trained_pure_sac 表示另行训练的纯策略；shared_actor_lambda_one_ablation 表示共享 actor 的 λ=1 端点消融。端点消融不能声称进行了独立 SAC 训练或公平独立最优比较。

这里的纯 SAC 指融合前动作完全由独立学习策略输出（λ=1）。它保留相同 MOE 观测中的 Boids 引导特征，使用单列统计的规则模仿初始化，并与其他方法共用动力学安全筛选；本实验不是去除全部规则信息、预热和安全模块的消融。

本次输入的 SAC 角色计数：{"independently_trained_pure_sac": 1200}

## 训练及收敛证据

训练预算耗尽、更新次数增加和一轮高完成率均不能证明收敛。本报告检查五个不同 step 的最终课程验证点，报告成功率、碰撞率、回报和成功完工时间的有限样本稳定性；即使 PASS 也只是经验平台期。训练模仿阶段与真正 SAC 更新分开统计。

step=0 是 Decision 模仿预热后、SAC 更新前的实际验证，不是随机初始化策略。完整曲线保留早期 RL 性能下降与随后恢复，不宣称单调上升。每轮复用同一开发验证场景池，验证机动倍率始终为 L_agi=1；final_curriculum 指训练所处课程阶段，不代表更换验证难度。重复五轮验证也不构成五倍的独立测试样本。

| 训练角色 | seed | RL 环境控制步 | SAC updates | BC 环境步 | BC updates | 所选权重 | 所选 step | 终止原因 | 五点平台期 |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| ARBoids | 41 | 85002 | 42246 | 3000 | 4000 | stable_best.pt | 70002 | empirical_plateau_criterion | PASS |
| ARBoids | 73 | 90000 | 44745 | 3000 | 4000 | stable_best.pt | 70002 | empirical_plateau_criterion | PASS |
| ARBoids | 109 | 60000 | 29745 | 3000 | 4000 | stable_best.pt | 50004 | empirical_plateau_criterion | PASS |
| SAC | 41 | 70002 | 34746 | 5000 | 8000 | stable_best.pt | 55002 | empirical_plateau_criterion | PASS |
| SAC | 73 | 60000 | 29745 | 5000 | 8000 | stable_best.pt | 40002 | empirical_plateau_criterion | PASS |
| SAC | 109 | 70002 | 34746 | 5000 | 8000 | stable_best.pt | 70002 | empirical_plateau_criterion | PASS |

权重从已满足平台期的最近五个开发点中按安全成功率、碰撞数和成功时间选择。表中 SAC updates 是整次训练实际更新数，所选较早 checkpoint 的更新数和 SHA256 另见评测 manifest；不能将最终训练预算全部归于较早所选权重。

v1.1 的验证快照及 stable_best.pt 使用 checkpoint_kind=inference_only，保存 actor 与种子、步数、分布定义等复现元数据，供控制和评测加载，不含用于续训的完整 Critic/优化器/replay。lower.pt 保留完整 actor、twin Critic、target Critic、优化器、熵温度、replay 和 RNG；融合训练保留 Decision 与 Adapter 两套温度状态，纯 SAC 旁路 Adapter。恢复训练必须使用完整训练快照；进行中的物理回合会重启，不能把续训描述为整条环境轨迹逐位接续。

| 开发验证角色/seed | step | 安全完成/回合 | 碰撞 | 成功平均时间(s) | 平均回报 |
|---|---:|---:|---:|---:|---:|
| ARBoids/41 | 0 | 47/60 | 0 | 39.149 | 19.346 |
| ARBoids/41 | 5004 | 14/60 | 0 | 92.814 | -1.244 |
| ARBoids/41 | 10002 | 36/60 | 0 | 41.056 | 13.577 |
| ARBoids/41 | 15000 | 42/60 | 0 | 35.648 | 17.344 |
| ARBoids/41 | 20004 | 55/60 | 0 | 37.809 | 23.952 |
| ARBoids/41 | 25002 | 55/60 | 0 | 37.863 | 23.816 |
| ARBoids/41 | 30000 | 60/60 | 0 | 29.403 | 26.642 |
| ARBoids/41 | 35004 | 59/60 | 0 | 30.775 | 25.330 |
| ARBoids/41 | 40002 | 57/60 | 0 | 37.339 | 24.778 |
| ARBoids/41 | 45000 | 60/60 | 0 | 30.760 | 26.516 |
| ARBoids/41 | 50004 | 58/60 | 0 | 31.750 | 25.208 |
| ARBoids/41 | 55002 | 60/60 | 0 | 32.129 | 26.292 |
| ARBoids/41 | 60000 | 60/60 | 0 | 33.712 | 26.459 |
| ARBoids/41 | 65004 | 60/60 | 0 | 30.452 | 26.660 |
| ARBoids/41 | 70002 | 60/60 | 0 | 29.982 | 26.669 |
| ARBoids/41 | 75000 | 60/60 | 0 | 30.177 | 26.658 |
| ARBoids/41 | 80004 | 60/60 | 0 | 31.397 | 26.624 |
| ARBoids/41 | 85002 | 60/60 | 0 | 30.862 | 26.562 |
| ARBoids/73 | 0 | 46/60 | 0 | 39.624 | 18.780 |
| ARBoids/73 | 5004 | 2/60 | 0 | 107.975 | -54.707 |
| ARBoids/73 | 10002 | 56/60 | 0 | 54.375 | 23.612 |
| ARBoids/73 | 15000 | 42/60 | 0 | 42.339 | 16.991 |
| ARBoids/73 | 20004 | 50/60 | 0 | 40.184 | 21.350 |
| ARBoids/73 | 25002 | 58/60 | 0 | 34.704 | 25.438 |
| ARBoids/73 | 30000 | 60/60 | 0 | 33.781 | 26.505 |
| ARBoids/73 | 35004 | 58/60 | 0 | 38.504 | 25.217 |
| ARBoids/73 | 40002 | 60/60 | 0 | 35.027 | 26.434 |
| ARBoids/73 | 45000 | 60/60 | 0 | 29.765 | 26.675 |
| ARBoids/73 | 50004 | 60/60 | 0 | 29.452 | 26.668 |
| ARBoids/73 | 55002 | 59/60 | 0 | 28.814 | 26.200 |
| ARBoids/73 | 60000 | 60/60 | 0 | 34.215 | 26.537 |
| ARBoids/73 | 65004 | 60/60 | 0 | 31.950 | 26.580 |
| ARBoids/73 | 70002 | 60/60 | 0 | 28.615 | 26.732 |
| ARBoids/73 | 75000 | 59/60 | 0 | 27.787 | 26.330 |
| ARBoids/73 | 80004 | 59/60 | 0 | 27.836 | 26.294 |
| ARBoids/73 | 85002 | 60/60 | 0 | 29.170 | 26.546 |
| ARBoids/73 | 90000 | 59/60 | 0 | 28.188 | 26.094 |
| ARBoids/109 | 0 | 46/60 | 0 | 39.705 | 18.789 |
| ARBoids/109 | 5004 | 41/60 | 0 | 45.927 | 16.138 |
| ARBoids/109 | 10002 | 14/60 | 0 | 68.679 | -12.894 |
| ARBoids/109 | 15000 | 14/60 | 0 | 74.279 | -36.712 |
| ARBoids/109 | 20004 | 46/60 | 0 | 39.275 | 19.149 |
| ARBoids/109 | 25002 | 58/60 | 0 | 34.916 | 25.339 |
| ARBoids/109 | 30000 | 59/60 | 0 | 35.025 | 25.788 |
| ARBoids/109 | 35004 | 58/60 | 0 | 32.822 | 25.451 |
| ARBoids/109 | 40002 | 60/60 | 0 | 29.049 | 26.676 |
| ARBoids/109 | 45000 | 60/60 | 0 | 28.341 | 26.677 |
| ARBoids/109 | 50004 | 60/60 | 0 | 27.155 | 26.706 |
| ARBoids/109 | 55002 | 60/60 | 0 | 29.142 | 26.567 |
| ARBoids/109 | 60000 | 60/60 | 0 | 28.727 | 26.500 |
| SAC/41 | 0 | 46/60 | 0 | 39.951 | 18.757 |
| SAC/41 | 5004 | 0/60 | 0 | — | -33.723 |
| SAC/41 | 10002 | 0/60 | 0 | — | -8.785 |
| SAC/41 | 15000 | 59/60 | 0 | 35.202 | 25.527 |
| SAC/41 | 20004 | 55/60 | 0 | 35.545 | 23.003 |
| SAC/41 | 25002 | 53/60 | 0 | 34.427 | 22.433 |
| SAC/41 | 30000 | 56/60 | 0 | 35.614 | 24.029 |
| SAC/41 | 35004 | 52/60 | 0 | 43.018 | 21.781 |
| SAC/41 | 40002 | 56/60 | 0 | 33.582 | 23.469 |
| SAC/41 | 45000 | 55/60 | 0 | 41.395 | 23.546 |
| SAC/41 | 50004 | 59/60 | 0 | 32.420 | 25.731 |
| SAC/41 | 55002 | 60/60 | 0 | 29.865 | 26.477 |
| SAC/41 | 60000 | 58/60 | 0 | 29.897 | 25.636 |
| SAC/41 | 65004 | 59/60 | 0 | 29.924 | 26.161 |
| SAC/41 | 70002 | 59/60 | 0 | 31.088 | 26.122 |
| SAC/73 | 0 | 46/60 | 0 | 39.279 | 18.835 |
| SAC/73 | 5004 | 2/60 | 0 | 100.325 | -6.204 |
| SAC/73 | 10002 | 3/60 | 0 | 40.133 | -6.237 |
| SAC/73 | 15000 | 57/60 | 0 | 32.001 | 24.936 |
| SAC/73 | 20004 | 57/60 | 0 | 28.481 | 24.360 |
| SAC/73 | 25002 | 60/60 | 0 | 29.315 | 26.579 |
| SAC/73 | 30000 | 60/60 | 0 | 28.463 | 26.652 |
| SAC/73 | 35004 | 59/60 | 0 | 32.248 | 25.841 |
| SAC/73 | 40002 | 60/60 | 0 | 27.677 | 26.688 |
| SAC/73 | 45000 | 60/60 | 0 | 28.481 | 26.657 |
| SAC/73 | 50004 | 60/60 | 0 | 30.267 | 26.606 |
| SAC/73 | 55002 | 59/60 | 0 | 29.162 | 25.960 |
| SAC/73 | 60000 | 59/60 | 0 | 28.421 | 25.255 |
| SAC/109 | 0 | 47/60 | 0 | 40.257 | 19.355 |
| SAC/109 | 5004 | 0/60 | 0 | — | -14.944 |
| SAC/109 | 10002 | 0/60 | 0 | — | -25.129 |
| SAC/109 | 15000 | 17/60 | 0 | 43.600 | 4.164 |
| SAC/109 | 20004 | 60/60 | 0 | 30.933 | 26.371 |
| SAC/109 | 25002 | 60/60 | 0 | 27.963 | 26.686 |
| SAC/109 | 30000 | 60/60 | 0 | 29.372 | 26.396 |
| SAC/109 | 35004 | 60/60 | 0 | 30.367 | 26.519 |
| SAC/109 | 40002 | 60/60 | 0 | 29.377 | 26.372 |
| SAC/109 | 45000 | 57/60 | 0 | 26.780 | 25.157 |
| SAC/109 | 50004 | 60/60 | 0 | 28.161 | 26.552 |
| SAC/109 | 55002 | 60/60 | 0 | 28.357 | 26.611 |
| SAC/109 | 60000 | 59/60 | 0 | 27.300 | 26.233 |
| SAC/109 | 65004 | 59/60 | 0 | 26.743 | 26.273 |
| SAC/109 | 70002 | 60/60 | 0 | 27.192 | 26.716 |

## 控制器行为核验

| 方法 | episode数 | episode平均学习权重的均值 | 学习权重最大值 | 每回合安全干预均值 | 每回合真实预测候选均值 | 每回合风险触发均值 |
|---|---:|---:|---:|---:|---:|---:|
| ARBoids | 1200 | 0.5910078517423205 | 0.999183177947998 | 21.794 | 39.890 | 2.720 |
| ArrivalCost+Fusion | 1200 | 0.590193934218814 | 0.9984163045883179 | 27.514 | 55.057 | 3.906 |
| Boids | 1200 | 0.0 | 0.0 | 15.990 | 45.180 | 2.170 |
| SAC | 1200 | 1.0 | 1.0 | 39.245 | 67.700 | 4.913 |

| ARBoids 训练seed | episode平均λ的均值 | 回合内λ标准差均值 | 实际安全干预总数 |
|---|---:|---:|---:|
| 109 | 0.663 | 0.101 | 11167 |
| 41 | 0.528 | 0.204 | 7844 |
| 73 | 0.582 | 0.161 | 7142 |

v1.1 在保留 MOE、Decision、动作条件 Adapter 均值层及联合动作 twin-Q 主干的基础上，将融合权重改为条件 squashed-Gaussian 分布，并把 Decision 与 Adapter 的概率密度/Jacobian 和独立熵温度纳入 SAC。测试时将条件高斯潜变量均值经有界变换得到 λ(s)，其可行范围仍为 [0,1]，没有将输出夹到验收区间 [0.15,0.85]，也没有固定常数代替学习权重。旧权重格式的 deterministic/noise 兼容分支不用于本版正式训练。

相同成功率或完成时间不能证明 SAC/Adapter 提供增益；是否优于 Boids 由保留的配对实测和反退化门禁判断。纯 SAC 表示安全滤波前的任务控制动作来自独立训练策略，所有方法共享同一动力学安全筛选器。图中的训练λ来自实际 replay-state 采样，表中评测λ来自活跃成员闭环执行，两者统计口径分开。

## 数据实测信息量

| 指标 | 实测值 |
|---|---:|
| Ch4 实际样本 / 独立起始快照 | 18576 / 240 |
| Ch4 组内成本差异达标比例 | 1.000 |
| Ch4 不可行或高安全成本样本 | 6887 |
| Ch5 实际任务级样本 | 2592 |
| Ch5 真实中途增援比例 | 0.375 |
| Ch5 失败或删失总比例 | 0.193 |
| Ch5 观测到的碰撞或任务时限失败 | 499 |
| Ch5 窗口截断右删失样本 | 0 |

Ch4 取样不可用尝试：0；Ch5 取样不可用尝试：0。这类轨迹的真实终局/时间及原始证据单独保留，不冒充可从非终止快照重新执行的标签。

label_horizon_censored 表示预先设置的观测窗口结束时仍未确认，不等同于任务最终失败；deadline_failure 与 observed_collision 才是实际观测到的任务失败。各类原始标签保留，组合比例仅用于用户指定的信息量门禁。


[训练与验证曲线 PDF](training_curves.pdf)

[代表轨迹、保持时间与覆盖诊断 PDF](representative_trajectories.pdf)。选择规则为每个规模/方法的成功时长中位数，再按场景 seed 选择失败案例；页数上限及所选 episode 在 JSON 中记录，不作为总体性能证据。

## 物理模型与参数

采用 [Fossen 官方 Marine Craft Model](https://www.fossen.biz/html/marineCraftModel.html) 的平面动力学结构：Mν̇+C(ν)ν+D(ν)ν=Bτ，地固匀速海流进入运动学。C 为反对称形式，阻尼耗散，双推进器输入限幅。这里是三自由度任务模型。

相对归档 ARBoids WAM-V 源码，保留艇体参数与双推进器接口，但修正了源代码的速度旋转/随机艏摇累积语义，采用标准 C(ν) 与水相对体速度。不能宣称新动力学与归档源码逐位等价；历史 source_check 对旧 marine 实现的核验不能替代本版本证据。显式 Euler 子步只近似连续系统，扫掠监测对应每个线性积分段。

下表区分源码默认值、场景显式值及物理生效范围；安全预测配置默认值直接读取源码，目标与场景范围直接读取冻结 JSON，实际训练配置由日志和 SHA256 追溯。

目标速度单位 m/s、转率 rad/s、加速度 m/s²、时间 s、角度 rad。实际倍率为 L_agi × target.agility，作用于目标速度/转率/加速度及适用模式的机动频率；bearing_amplitude 按模式作用于正弦幅度或方位规避切向增益。真实轨迹敏感性见 no_dead_scenario_parameters 门禁，元数据与物理参数分开列明。

| 参数 | 数值或范围 | 来源 |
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
| velocity probe (s) | 4 × 0.1 = 0.4 | env.safety fixed velocity-projection constants |
| half-space projection passes | 3 | env.safety fixed velocity-projection constants |
| nearby projection radius (m) | 24.0 | env.safety fixed velocity-projection constants |
| USV / target separation gains (1/s) | [0.55, 0.6] | env.safety fixed velocity-projection constants |
| safety_enabled | True | env.safety config fallback read from source |
| safety_margin | 3.0 | env.safety config fallback read from source |
| safety_planning_yaw_rate | 0.65 | env.safety config fallback read from source |
| safety_prediction_dt | 0.1 | env.safety config fallback read from source |
| safety_prediction_horizon_max | 4.5 | env.safety config fallback read from source |
| safety_prediction_horizon_min | 1.2 | env.safety config fallback read from source |
| safety_prediction_margin | 0.8 | env.safety config fallback read from source |
| safety_reaction_time | 0.6 | env.safety config fallback read from source |
| frozen target acceleration_max | [0.3, 0.6499999999999999] | minimum/maximum across actual supplied frozen JSONs |
| frozen target agility | [0.9976511757390141, 1.1023956357915703] | minimum/maximum across actual supplied frozen JSONs |
| frozen target apf_gain | [1.2, 4.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target bearing_amplitude | [0.35, 1.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target cruise_heading | [-3.7032257098124646, 3.713543265126773] | minimum/maximum across actual supplied frozen JSONs |
| frozen target cruise_speed | [0.5926482228741462, 2.208270915026106] | minimum/maximum across actual supplied frozen JSONs |
| frozen target deadline | [180.0, 339.9534549346864] | minimum/maximum across actual supplied frozen JSONs |
| frozen target max_speed | [0.6504151440849106, 2.2999135131640145] | minimum/maximum across actual supplied frozen JSONs |
| frozen target max_turn_rate | [0.07, 0.29000000000000004] | minimum/maximum across actual supplied frozen JSONs |
| frozen target phase | [-3.1297653284254174, 3.023371594446142] | minimum/maximum across actual supplied frozen JSONs |
| frozen target response_time | [0.8, 1.5] | minimum/maximum across actual supplied frozen JSONs |
| frozen target rho_target | [32.0, 32.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target sine_frequency | [0.035, 0.11] | minimum/maximum across actual supplied frozen JSONs |
| frozen target turn_sign | [-1.0, 1.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen target modes | ['apf', 'bearing', 'circle', 'linear', 'sine'] | actual supplied frozen JSONs |
| frozen config T_hold | [8.0, 8.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config dt_config | [1.0, 1.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config dt_control | [0.2, 0.2] | minimum/maximum across actual supplied frozen JSONs |
| frozen config dt_sim | [0.05, 0.05] | minimum/maximum across actual supplied frozen JSONs |
| frozen config horizon | [180.0, 360.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config phi_gap_max | [2.792526803190927, 2.792526803190927] | minimum/maximum across actual supplied frozen JSONs |
| frozen config r_max | [19.0, 19.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config r_min | [13.0, 13.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config r_safe | [5.0, 5.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config radius | [16.0, 16.0] | minimum/maximum across actual supplied frozen JSONs |
| frozen config scheduling_period | [12.0, 12.0] | minimum/maximum across actual supplied frozen JSONs |
| effective frozen target max_speed | [0.6562357717114979, 2.5000000000000004] | L_agi × target.agility × declared parameter, from supplied JSONs |
| effective frozen target cruise_speed | [0.6084693925503321, 2.4029265746112034] | L_agi × target.agility × declared parameter, from supplied JSONs |
| effective frozen target max_turn_rate | [0.06985340576264563, 0.3194933722508661] | L_agi × target.agility × declared parameter, from supplied JSONs |
| effective frozen target acceleration_max | [0.299371738982767, 0.7161058343553894] | L_agi × target.agility × declared parameter, from supplied JSONs |
| effective frozen target sine_frequency | [0.03508946041257134, 0.12091558353393991] | L_agi × target.agility × declared parameter, from supplied JSONs |
| frozen current speed (m/s) | [0.00019272657938659954, 0.07914479645457319] | actual supplied frozen JSONs |

## 模块映射与保留边界

| 功能 | 当前入口 | 边界 |
|---|---|---|
| 统一物理时钟与 FSM | env/world.py | 只有 World.step 推进物理；分配与释放不传送艇体。 |
| 三自由度模型与扫掠覆盖 | env/dynamics.py; env/geometry.py | 连续保持必须满足有效数量、环带和最大角隙；失败立即清零。 |
| 全局安全 | env/safety.py | 全局速度投影结合转向/制动时间风险；批量候选执行真实 3-DoF 推力预测及同一目标/APF运动，再对替代动作检查所有艇/目标。经验性有限视野筛选，不是零碰撞定理。 |
| 原低层结构 | control/sac.py | 保留 MOE、Gaussian Decision、Adapter、联合动作 twin-Q、SAC；观测/奖励按新任务重写。 |
| ARBoids Mean Observation Embedding | control/sac.py:MeanObservationEmbedding | ego、Boids、邻居均值三分支；邻居掩码支持 3–6 艇。 |
| ARBoids Decision / Adapter / Critic | control/sac.py | v2条件高斯融合分布、独立Decision/Adapter熵温度、联合动作双Q；保留512宽主干，不再采用v1独立加噪后裁剪的权重训练语义。 |
| ARBoids Boids / curriculum | control/guidance.py; control/train.py | 分离、对齐、聚合、参考方位与目标速度前馈；目标机动倍率课程。 |
| 融合、匹配与物理 rollout | control/controller.py; control/matching.py; control/rollout.py | 真实积分比较配置；未实现 Transformer/CEM 创新。 |
| 事件调度与四基线 | scheduling/engine.py; scheduling/baselines.py; scheduling/alns.py | 启动/释放/周期/风险事件；GenericALNS 使用随机/最差/相关破坏、贪心/Regret-2 修复、轮盘赌历史评分和退火接受。实际算子及权重更新日志纳入门禁。 |
| 解析调度估计 | scheduling/model_core.py; scheduling/calibration.py | 三个控制器种子的dev实测标定12个规模×机动档位，Beta收缩概率与实测剩余时长估计仅用于规划；所有格子的真实样本量及校准SHA可追溯，绝不推进物理时钟。 |
| HeteroMRTA Attention / REINFORCE / CFM 历史适配 | baselines/archived_rl_scheduler/legacy_marine/attention.py; scheduler.py; upper_train.py; upper.pt | 只读参考归档；不再训练、不再适配 CFM。原始完整源码另保留于 refs/HeteroMRTA。 |

## 数据 Schema 与重放

Ch4 `usv-ch4-rollout-v1` 保存原状态、候选 π/λ、真实有限视野 rollout J、分项成本、可行性及前后状态身份。Ch5 `usv-ch5-efficacy-v1` 保存任务阶段、成员变化、真实未来确认/剩余时长或删失结果。两者均需要 JSON Schema 与语义校验，不能用解析效能填标签。快照包含六维艇状态、目标状态、时钟、FSM、保持计时、配置、RNG 和安全滤波状态。

Ch4 同时保留 Top-K 与未筛选的随机方位匹配以覆盖高安全代价配置；fixed-early-times-v2 使用预先指定的 0/3/6/9/12 秒取样，不将过早终局回退为 C-dt 状态。同状态成本标准差仍按预先声明的 1e-3 相对阈值检验，H20与代价定义不变。Ch5 pressure-v1 在独立 train/development 数据中预注册绝对时限 30/60/120/180 秒和固定 H180，50%请求early、50%请求holding，每完整192设计块预定37.5%中途增援；实际阶段与增援比例按真实轨迹统计。holding等待到首次阈值或 min(30秒,时限/2)，哪项先到就取当前实际状态；过早终局保留unavailable原始轨迹，不回退C-dt，也不删正负标签来满足比例。

pressure-v1 是任务时限分层数据设计，其样本频率不是自然任务风险概率。源场景SHA、配置后SHA、时限/阶段/增援arm/设计概率、observed_failure/right_censored/unavailable均可追溯。自然分布解析调度标定保持原dev任务时限和H180，显式拒绝pressure样本。样本量、组内信息量及失败/删失比例仍从实际JSONL自动计算，任何未满足项保持FAIL。

pressure-v2 保留四个绝对时限、H180、阶段规则和物理，仅预注册边界加密槽序列 [30,30,30,60,120,180]：30秒层权重1/2，其他各1/6。每allocation block有288个分配槽、仍只有192个独特因子格；30秒格设计概率1/96，其他格1/288，单个分配槽概率1/288。规模/机动/阶段/arm继续平衡，正式数据使用新train种子；开发集的两份pressure-v1失败试验完整保留，不删除正负样本，也不将输入层加密后的频率解释为自然失败概率。实际使用协议和全部未完成取样核账见schema门禁的collection_accounting。

评估 episode 为 `usv-foundation-evaluation-v1`；配套 NPZ 保存 time/state/target_pos/target_vel/assignments/hold/gaps/valid_counts/confirmed。`confirmation_checks` 区分 started_at、actual_completion_time 和 hold_required；τ 表示连续保持要求，不能改称预计到达时间。

## 已知边界与后续研究

v1.0 的简单场景保留为历史回归。v1.1 的 train/dev/eval 单独记录场景身份和冻结 SHA；参数审计自动核验分离性与冻结早于评测的时序，不能仅凭这些文件证明实验者从未使用后续 eval 反馈。实验决策过程以研究计划与运行日志为准。目标 APF 依赖艇的位置，同一初始场景下不同策略的内生目标轨迹可不同。

当前基准初始安全，包含非均匀分布、同侧接近与航迹交叉以及不同机动能力/时限，不预设每个场景都可安全完成；没有海浪随机载荷或传感误差。目标完成时由外部接管、停留在完成位置并继续作为障碍。持续条件按每个 dt_sim 线性积分段检测，确认时间量化到积分边界，延迟不超过 dt_sim。预测筛选在有限时域内保持候选推力，实际执行仍按反馈滚动更新；该经验机制不构成真实海试安全保证。

若配置模仿初始化，其真实物理采样和更新在日志中单独计数；进入 SAC 后没有教师损失。曲线的 step 0 是模仿初始化后、SAC 更新前的真实测量，不是未训练随机策略；平台期与学习提升门禁仍只使用后续真实 validation 记录。图表保留全部提供的早期和后期记录，不删除表现差的阶段。权重选择仅依据开发验证，冻结评测使用预先选定的同一主权重，不逐场替换 checkpoint。

未实现后续两个创新方向：Transformer/CEM 配置学习，以及 Set Transformer 效能模型/三类自定义 ALNS 算子。当前规则和通用 ALNS 是工程基线。经验平台期、有限批次高成功率和安全滤波均不构成最优性或全局安全证明。

## 复现与校验

实际输入路径、命令、日志摘要及 SHA256 见下列文件。生成器不会补跑或臆测任何检查。

- [完整机器可读报告](report.json)
- [门禁 JSON](acceptance_gates.json)
- [SHA256 清单](checksums.json)
- [SHA256 文本](checksums.sha256)

```bash
python -X utf8 scripts/build_foundation_report.py --dataset /root/autodl-tmp/usv_foundation_v11/data/benchmarks_v11/eval --dev-dataset /root/autodl-tmp/usv_foundation_v11/data/benchmarks_v11/dev --scenario-audit /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/scenario_audit.json --evaluation /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/single --evaluation /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/multi --ch4 /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/ch4 --ch5 /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/ch5 --checks /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/checks/actual_checks.json --out /root/autodl-tmp/usv_foundation_v11/results/v11/reproduction/report --hash-all-evidence --fail-on-incomplete --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/fusion_seed_41 --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/fusion_seed_73 --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/fusion_seed_109 --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/sac_seed_41 --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/sac_seed_73 --training /root/autodl-tmp/usv_foundation_v11/results/v11/main_training/sac_seed_109
```
