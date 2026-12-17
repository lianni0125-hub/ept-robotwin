<div align="center">

# Code Can Learn.

**Embodied Post-Training on RoboTwin**

English · [简体中文](README.zh-CN.md) · [📄 Technical report](docs/report.pdf) · [Run the agent](docs/usage.md)

**100/100 clean placements** · **14.074 kB of frozen adaptation data** · **No neural policy checkpoint**

Local evaluation of one task, `place_empty_cup`, on reused instances.

![Aloha-AgileX inspecting the cup with its wrist camera before placement](docs/wrist.gif)

*Separate simulation recording · [Regular placement](docs/regular.gif) · [Left wrist](docs/left.gif)*

</div>

## 🤖 What can a program learn?

[Hanxiao Jiang and colleagues](https://arxiv.org/abs/2611.40331) turned expert demonstrations into an executable cup-placement program. Their [Pixel Code Policy (PCP)](https://github.com/Jianghanxiao/PixelCodePolicy) already knows how to grasp, carry and release a cup. **What should the robot still learn for itself?**

One answer is surprisingly small. When closing the gripper, one arm learned to move **0.69 mm lower**. The other learned to move **2.06 mm higher**. The engineer specified a range. Trials determined the direction, magnitude and conditions for reuse.

> **Robotics defines the potential. Learning realizes it.**
>
> A controller gives the robot a repertoire. Embodied Post-Training (EPT) lets it explore that repertoire, keep useful corrections and decide when to apply them.

## 🎛️ Nine knobs, two timescales

A knob is a bounded parameter whose effect an engineer can inspect. Three affect detection, three adjust height during manipulation and three shift the release position.

1. **Explore.** Rank visual candidates on recorded frames. For each arm, start with three structured probes, then use Bayesian optimization to propose further trials.
2. **Protect existing skills.** Compare candidates on matched starts. A regression can veto an otherwise promising candidate. Coverage, a plateau or budget limits can end a search.
3. **Remember selectively.** Retain checked values with their scope. The agent considers the arm, cup–pad geometry and conflicting evidence. Unsupported matches fall back to defaults.
4. **Act with frozen experience.** The robot can move its wrist to get another view and then reconsider the grasp. It need not retrain or run the optimizer during a placement.

### What did it actually retain?

| [Frozen record](cup/data/memory.json) | Approach | Gripper seating | Transport | Release XYZ |
|---|---:|---:|---:|---:|
| Arm 0 | −2.98 mm | −0.69 mm | 0 | unchanged |
| Arm 1 | −4.54 mm | +2.06 mm | +3.35 mm | unchanged |

The visual solver selected a circularity threshold of **0.625** from a default of 0.75. Color tolerance and minimum area stayed unchanged. The [report](docs/report.pdf) follows this decision from replay to simulation to storage.

**Is this rule-based?** Rules supply the actions, limits and acceptance checks. The [search](cup/training.py) selects settings from trial feedback. The [router](cup/routing.py) determines when stored evidence applies. Without an observation action, no amount of tuning release height could let the robot see around an obstruction.

## 📊 What worked?

| Local evaluation | Clean | Randomized |
|---|---:|---:|
| Frozen clean policy | **100/100** | 1/100 |
| Separate extension | — | **47/100** |

The clean agent used its regular route 96 times and invoked recovery four times. Both routes can use learned settings. In an earlier paired check, enabling memory raised targeted successes from 12/14 to 14/14. Both versions scored 19/20 on a random sample.

**Why the gap?** In 27 unsuccessful extension episodes, the agent failed to locate or confirm the destination pad. The logs point to two different experiments, improving the view and improving agreement between views. We can test each while keeping the grasp routine fixed.

The extension followed direct-transfer diagnostics and changed both perception and the use of arm offsets. These are local development results on reused scenes. [Evaluation history, upstream comparison and failure counts](docs/results.md)

## 📦 How much intelligence fits in a kilobyte?

The two variants share **14,074 bytes** of frozen adaptation data, including a template. The audited package with PCP and policy code occupied **609,895 bytes** before publication assets. Storage measures what the agent retains on disk. It excludes simulator dependencies and runtime memory.

The deeper question is whether a growing collection of validated experiences can help on unfamiliar scenes without disrupting old skills. This repository gives you a small, inspectable case to study.

## 🚀 Try it locally

```sh
git clone https://github.com/lianni0125-hub/ept-robotwin.git
cd ept-robotwin
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m cup.evaluate --help
```

Use Python 3.12 in a fresh environment. Offline checks need no GPU. [Simulation setup and commands](docs/usage.md) require RoboTwin and compatible rendering. The repository includes frozen policies and training components. Full historical training requires additional trial inputs and orchestration.

**Version note.** This source includes a direct-grasp initialization fix. The archived scores predate that fix. We have not repeated the full suite on the release.

## 📚 Credit and citation

Please credit both the EPT study and the PCP work that made it possible.

- Anni Li (2026). [How Much Intelligence Fits in a Kilobyte? Embodied Post-Training on RoboTwin](docs/report.pdf). Technical report.
- Hanxiao Jiang, Chenhao Hong, Qinxi Yu, Yuwen Gong, Shenlong Wang and Yunzhu Li (2026). [Pixel Code Policy](https://arxiv.org/abs/2611.40331). [Original cup controller](https://github.com/Jianghanxiao/PixelCodePolicy/tree/40cc4d5e27d2d4557546d7d0b4d50d5721dd3703/robotwin/place_empty_cup/policy).
- Tianxing Chen et al. [RoboTwin 2.0](https://arxiv.org/abs/2506.18088). [Simulator and benchmark](https://github.com/RoboTwin-Platform/RoboTwin).

[MIT for EPT code](LICENSE) · [Upstream MIT](upstream/LICENSE) · [Attribution and media](NOTICE.md)
