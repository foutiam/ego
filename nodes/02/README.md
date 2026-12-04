# 02 · 物体感知与追踪

先生成 01 交付和 03 的快速触觉结果 `hand03_touch_fast`，并在 1.5 选择物体模型。快速触觉只读取 01 的触觉端口，可先于 02 单独生成。02 默认计算顺序为共享感知、桌面支撑、逐帧位姿测量、视觉证据、S4 + 触觉 v3。

工作台默认优先远端并在无合适远端时改用本机。直接本地计算用 `python nodes/02/entry.py --segment <segment-key>`。共享感知及位姿阶段使用 `ego-gpu`，因子图使用 `ego-recon`。

用户需另外取得已具备许可的 [FoundationPose](https://github.com/NVlabs/FoundationPose)、[FoundationStereo](https://github.com/NVlabs/FoundationStereo)、[SAM 2](https://github.com/facebookresearch/sam2) 和 [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base)。按根 README 的模型根配置放置检查点。FoundationPose 与 FoundationStereo 保留各自上游的使用条款。
