# Fixed fusion development capacity diagnostic

Existing validation records only. Not formal eval, not a three-seed conclusion. All terminal outcomes retained.

|Checkpoint|Subset|m|n|Safe|Collision|Timeout|Success mean (s)|Success median (s)|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|73@320000|all|3|25|15|0|10|33.843|30.900|
|73@320000|all|4|25|18|1|6|35.953|30.775|
|73@320000|all|5|25|20|2|3|33.367|31.450|
|73@320000|all|6|25|19|0|6|33.608|29.900|
|73@320000|high|3|8|3|0|5|51.000|53.200|
|73@320000|high|4|8|5|1|2|48.960|43.050|
|73@320000|high|5|8|5|1|2|42.760|35.300|
|73@320000|high|6|8|3|0|5|50.967|47.100|
|41@310000|all|3|25|13|1|11|41.423|34.800|
|41@310000|all|4|25|14|2|9|31.943|29.550|
|41@310000|all|5|25|16|1|8|31.837|30.350|
|41@310000|all|6|25|16|2|7|30.241|26.225|
|41@310000|high|3|8|0|1|7|—|—|
|41@310000|high|4|8|1|1|6|55.750|55.750|
|41@310000|high|5|8|2|1|5|43.725|43.725|
|41@310000|high|6|8|0|1|7|—|—|

## Within-checkpoint 3→5 comparisons

|Checkpoint|Subset|Paired n|Safe Δ (pp)|Collision Δ (pp)|Gains / losses|Common-safe n|Common-safe mean time Δ5−3 (s)|
|---|---|---:|---:|---:|---:|---:|---:|
|fusion_seed_73_step_320000|all|25|20.0|8.0|7 / 2|13|0.023|
|fusion_seed_73_step_320000|high|8|25.0|12.5|4 / 2|1|9.600|
|fusion_seed_41_step_310000|all|25|12.0|0.0|4 / 1|12|-11.879|
|fusion_seed_41_step_310000|high|8|25.0|0.0|2 / 0|0|—|

Per-cell success times condition on that cell succeeding. Paired times use only common-safe cases and report their n.
High tier comes from explicit difficulty labels; missing labels require a verified dev source SHA, never seed-number inference.
Input selected lines are retained byte-for-byte with their SHA256. Full live-log hashes describe the captured read, which may differ after later appends.
