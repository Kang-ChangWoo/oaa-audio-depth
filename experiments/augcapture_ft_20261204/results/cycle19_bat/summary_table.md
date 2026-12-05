# Cycle 19 BatVision: clean-anchored training, 3 seeds per arm

TEST manifest (120, yaw-stratified; BatVision paper clean 0.2512, prior 0.7873):

| arm (3 seeds) | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|
| control | 0.2509 +- 0.0004 | 0.7546 | 1.2684 | 1.0154 | 1.2092 | 0.7781 |
| plain P0.7 | 0.2817 +- 0.0027 | 0.3020 | 0.4004 | 0.4487 | 0.7239 | 0.5265 |
| paired | 0.2653 +- 0.0015 | 0.2891 | 0.4380 | 0.4628 | 0.7457 | 0.5687 |
| paired+consist | 0.2645 +- 0.0008 | 0.2889 | 0.4130 | 0.4516 | 0.7301 | 0.5571 |

VAL manifest (120, yaw-stratified; BatVision paper clean 0.2930, prior 0.7583):

| arm (3 seeds) | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|
| control | 0.2928 +- 0.0009 | 0.6653 | 1.1140 | 0.9337 | -- | -- |
| plain P0.7 | 0.3069 +- 0.0014 | 0.3162 | 0.4064 | 0.4313 | -- | -- |
| paired | 0.2935 +- 0.0004 | 0.3063 | 0.4347 | 0.4668 | 0.7059 | 0.5264 |
| paired+consist | 0.2921 +- 0.0012 | 0.3069 | 0.4120 | 0.4527 | 0.6911 | 0.5205 |
