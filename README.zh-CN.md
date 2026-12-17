<div align="center">

# 🤖 代码也能学习。

**Embodied Post-Training on RoboTwin** · [🧭 EPT 框架与预印本](https://github.com/lianni0125-hub/embodied-post-training)

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25340707.svg)](https://doi.org/10.5281/zenodo.25340707)

## 🏆 KB 级具身智能体，追平榜单单项最高分！

### 💯 RoboTwin 放空杯 · 正常环境 · 本地评测 100/100

**💾 策略包 609.9 kB · 🎛️ 9 个旋钮 · 无需神经网络策略权重**

[English](README.md) · 简体中文 · [📄 技术报告](docs/report.pdf) · [运行说明](docs/usage.md)

</div>

<div align="center">

| 方法 | 正常环境成功率 | 数据来源 |
|:---|---:|:---|
| **EPT × Pixel Code Policy** | **100%** | 本地评测 |
| GO-3 Nano Preview | 100% | 公开榜单 |
| PICA-WAM | 98% | 公开榜单 |
| π0.5 | 96% | 公开榜单 |
| Xiaomi Robotics-0 | 92% | 公开榜单 |
| π0 · Single | 37% | 公开榜单 |

</div>

在放空杯这一项，我们的本地成绩与[官方榜单](https://robotwin-platform.github.io/leaderboard)最高公开分数持平，数值高于部分 VLA 和 WAM 模型。开发中复用了评测场景，表中仅对照公开数值，未进行同协议盲测或官方排名。[评测条件与版本 →](docs/results.md)

<div align="center">

![机械臂利用腕部相机再次观察，随后抓起并放置杯子](docs/wrist.gif)

*单独录制的仿真演示 · [常规放置](docs/regular.gif) · [左腕观察](docs/left.gif)*

</div>

## 💡 一段已经会放杯子的程序，还能学到什么？

[Jiang 等人](https://arxiv.org/abs/2611.40331)通过 [Pixel Code Policy（PCP）](https://github.com/Jianghanxiao/PixelCodePolicy) 将专家示范转化为可执行的机器人程序。这个开源程序已经知道如何抓起杯子、搬运、松手。**还有哪些决定，值得交给机器人自己试？**

举个小到毫米的例子。同样是闭合夹爪，一条臂学到要**降低 0.69 毫米**，另一条臂却要**升高 2.06 毫米**。工程师给出了可调范围。试探结果决定往哪调、调多少，以及在什么条件下值得复用。

> **Robotics defines the potential. Learning realizes it.**
>
> 机器人学定义潜能，学习让潜能得以发挥。已有控制器给出了行动能力，EPT 让机器人通过试探积累经验，并在合适的情境中调用它。

## 🎛️ 九个旋钮，两个时间尺度

旋钮是作用明确、范围有限的可调参数。三个影响视觉识别，三个调整操作过程中的高度，另外三个调整放置位置。

1. **主动试探。** 视觉求解器先通过图像重放给候选方案排序。两条臂分别从三次结构化试探开始，再由贝叶斯优化根据反馈提出新方案。
2. **保护已有能力。** 在相同起点上比较候选方案。即使总体分数提高，破坏已有成功也可能被否决。覆盖充分、进展停滞或预算耗尽都可能让搜索停下。
3. **有条件地记住。** 经验同时保存参数和适用条件。调用时检查机械臂、杯子与杯垫的相对位置，以及是否有冲突证据。缺乏支持时沿用默认值。
4. **冻结后执行。** 机器人可以移动腕部，再看一眼，然后决定是否抓取。新观测可以改变下一步行动，无须现场重训或重新拟合求解器。

### 它最终学到了什么？

| [冻结经验](cup/data/memory.json) | 接近 | 夹爪就位 | 搬运 | 放置三轴 |
|---|---:|---:|---:|---:|
| 臂 0 | −2.98 mm | −0.69 mm | 0 | 不变 |
| 臂 1 | −4.54 mm | +2.06 mm | +3.35 mm | 不变 |

视觉求解器将圆度阈值从 0.75 调整到 **0.625**，保留了原来的颜色容差和最小面积。[技术报告](docs/report.pdf)展示了候选比较、仿真反馈和最终保存的记录。

**这算基于规则吗？** 工程师设计了动作、边界和验收规则。[学习程序](cup/training.py)依据试探结果选择参数，[经验匹配机制](cup/routing.py)决定何时复用。举例来说，要看清被遮挡的目标，首先得让机器人有能力换个角度看。单靠调整放置高度，试多少次也无法获得这个视角。

## 📊 实验结果

| 本地评测 | 正常环境 | 扰动环境 |
|---|---:|---:|
| 冻结的正常版 | **100/100** | 1/100 |
| 独立扰动扩展版 | — | **47/100** |

正常环境有 96 局走常规路径，4 局启动恢复。两条路径都能调用学习成果。早期配对验证中，启用经验库后，定向样本从 12/14 提升到 14/14，随机样本两组均为 19/20。

**🔍 下一步，机器人该看哪里？** 扩展版有 27 局停在杯垫检测或确认环节。找不到杯垫时，可以试着改善视角。已经找到候选却无法确认时，可以检查不同视角的判断能否相互印证。两项实验都可以保留原有抓取程序。

我们在同一组场景上反复评估。根据直接迁移时的观察，扩展版加强了多视角确认，并在主动搬运时停用已学的动作偏移。[评测记录、版本对应与 PCP 对照 →](docs/results.md)

## 📦 一千字节能容纳多少智能？

两版冻结适应数据合计 **14,074 字节**，包含一个模板。计入 PCP 和自研策略等文件，发布前审计快照共 **609,895 字节**。这是磁盘存储量，未计入后来加入的报告、演示媒体、仿真依赖和运行内存。

更值得继续研究的是，当经验越来越多，机器人能否在陌生场景中获得更多收益，同时保住已经掌握的能力？这个项目提供了一个可以逐项检查的实例。

## 🚀 本地体验

```sh
git clone https://github.com/lianni0125-hub/ept-robotwin.git
cd ept-robotwin
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m cup.evaluate --help
```

推荐 Python 3.12 独立环境。离线检查用 CPU 即可。仓库提供冻结策略和训练组件。准备好 RoboTwin 和渲染环境后，即可[运行仿真 →](docs/usage.md)

## 📚 致谢与引用

感谢 PCP 作者公开完整的杯子操作程序，也感谢 RoboTwin 团队提供仿真任务与裁判。引用本工作时，请同时注明 EPT 和 PCP 的贡献。

- Anni Li (2026). [How Much Intelligence Fits in a Kilobyte? Embodied Post-Training on RoboTwin](https://doi.org/10.5281/zenodo.25341008). 技术报告 v2.0, Zenodo. [PDF](docs/report.pdf) · [BibTeX](CITATION.bib)
- Hanxiao Jiang, Chenhao Hong, Qinxi Yu, Yuwen Gong, Shenlong Wang and Yunzhu Li (2026). [Pixel Code Policy](https://arxiv.org/abs/2611.40331). [Original cup controller](https://github.com/Jianghanxiao/PixelCodePolicy/tree/40cc4d5e27d2d4557546d7d0b4d50d5721dd3703/robotwin/place_empty_cup/policy).
- Tianxing Chen et al. [RoboTwin 2.0](https://arxiv.org/abs/2506.18088). [Simulator and benchmark](https://github.com/RoboTwin-Platform/RoboTwin).

[MIT for EPT code](LICENSE) · [Upstream MIT](upstream/LICENSE) · [Attribution and media](NOTICE.md)
