# What the numbers measure

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Report](report.pdf)

## Development checks

Only access to the library changed within each pair on an earlier controller. The two recovered starts used visual experience. Both conditions missed the same random start. Three starts appear in both strata, so avoid pooling.

| Clean starts | Empty | Populated | Gained | Lost |
|---|---:|---:|---:|---:|
| Targeted | 12/14 | 14/14 | 2 | 0 |
| Random draw from 64 | 19/20 | 19/20 | 0 | 0 |

## Archived local evaluation

RoboTwin 2.0, Aloha-AgileX, 500 steps, environment success flag. The policies receive RGB and measured end-effector and gripper state. We used 50 clean demonstrations, additional simulator trials and diagnostic image perturbations. Development reused evaluation instances. The randomized extension followed inspection of the direct transfer run and used clean scenes for further learning. We compared seeds and checked initial-state hashes where records were complete. No online library updates occurred during evaluation.

| Environment | Controller | Successes |
|---|---|---:|
| Clean | EPT clean | 100/100 |
| Randomized | Upstream PCP, our local run | 0/100 |
| Randomized | Same EPT clean policy | 1/100 |
| Randomized | EPT extension | 47/100 |

The extension changed visual checks and view fusion. Active transport bypassed learned arm offsets. The 53 failures include 12 missing pads, 15 unconfirmed pads, 7 unresolved outcomes, 3 unverified lifts, 14 completed motions without task success and 2 execution errors. These categories record where execution ended. The integrated comparison cannot isolate the effect of any one component.

## Three demonstration recordings

Separate clean simulator captures, excluded from the totals. Playback speed is illustrative. The left-arm recording took 225 steps, while the archived episode in Figure 5 took 205.

| [Regular placement](regular.gif) | [Right wrist](wrist.gif) | [Left wrist](left.gif) |
|---|---|---|
| 148 steps | 214 steps | 225 steps |

## Storage and versions

The audited pre-publication snapshot comprised 517,664 bytes of upstream files, 48,065 bytes of custom policy source, 14,074 bytes of frozen adaptation data including a template, and 30,092 other bytes. Total 609,895 bytes, decimal kB. Documentation and media added for GitHub are outside that count. It excludes simulator assets, dependencies, training and runtime memory.

The distributed source includes a later fix to preserve the initial pose on direct grasp paths. Archived benchmark scores apply to the evaluated builds. The recordings do not establish full-suite parity. This is a local study, with no official leaderboard claim.
