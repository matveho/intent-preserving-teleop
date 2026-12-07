# Teleoperation evaluation report

| Condition | Trials | Successes | Failures / interruptions | Error rate | Mean time (s) | Mean final error (m) | Mean ease (1–5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 10 | 6 | 4 | 0.4 | 22.117 | 0.029231 | 3.5 |
| aggressive | 10 | 6 | 4 | 0.4 | 15.97 | 0.025548 | 3.6 |

Small pilot; descriptive results only, not a conclusive statistical comparison.

## Trial details

| # | Condition | Episode | Outcome | Time (s) | Final error (m) | Ease | Reason / comment |
|---:|---|---|---|---:|---:|---:|---|
| 1 | direct | 20261207T224136-c693b802473a | failure_collision | 10.119 | 0.007381 | 3 |  |
| 4 | direct | 20261207T224301-eb45ce2a65ba | failure_collision | 24.54 | 0.030004 | 2 |  |
| 5 | direct | 20261207T224344-8473337d9816 | success | 27.04 | 0.036011 | 5 |  |
| 7 | direct | 20261207T224452-176e21085167 | success | 22.2 | 0.036196 | 4 |  |
| 9 | direct | 20261207T224548-3218cf317fd0 | success | 20.94 | 0.035555 | 4 |  |
| 12 | direct | 20261207T224736-22b452834c45 | failure_collision | 7.419 | 0.0026 | 4 | Operator error |
| 14 | direct | 20261207T224846-04383861ca9b | success | 27.719 | 0.036299 | 1 |  |
| 16 | direct | 20261207T224943-06e3bc37256f | success | 24.98 | 0.035719 | 4 |  |
| 18 | direct | 20261207T231008-c3749828c1df | failure_collision | 29.059 | 0.035832 | 4 |  |
| 19 | direct | 20261207T231059-4b98ad389320 | success | 27.159 | 0.036712 | 4 |  |
| 2 | aggressive | 20261207T224210-f2dfb51c0f19 | failure_collision | 12.3 | 0.012142 | 3 |  |
| 3 | aggressive | 20261207T224232-aa5be466a5bc | failure_collision | 14.86 | 0.013131 | 3 |  |
| 6 | aggressive | 20261207T224424-353694636fc5 | success | 14.039 | 0.036896 | 5 |  |
| 8 | aggressive | 20261207T224523-5f9791357e75 | success | 15.38 | 0.036506 | 5 |  |
| 10 | aggressive | 20261207T224616-5f59e4009f83 | failure_collision | 9.979 | 0.00511 | 2 |  |
| 11 | aggressive | 20261207T224642-a0525c04de65 | success | 20.28 | 0.035695 | 4 | Nearly clipped edge |
| 13 | aggressive | 20261207T224809-1801326558d7 | success | 21.34 | 0.036828 | 3 |  |
| 15 | aggressive | 20261207T224924-af0161a680bf | failure_collision | 7.94 | 0.006534 | 2 |  |
| 17 | aggressive | 20261207T225030-8e211828176d | success | 27.54 | 0.036432 | 4 |  |
| 20 | aggressive | 20261207T231139-75c26b8e6e89 | success | 16.04 | 0.036201 | 5 |  |

## Excluded attempts

- Trial 18 (20261207T225105-55b92823c8d7): success; Repeated after interrupted session because the ease rating was not saved and could not be recalled
