# 1.5 · 物体模型

在工作台的 1.5 节点选择来源，随后查看生效的片段和模型。

| 来源 | 数据工作区路径 | 操作 |
| --- | --- | --- |
| 06 模型 | `outputs/toporetarget-human-pilot-20261026/viewer/objects07/library.json` 及其模型描述与网格 | `python nodes/15/entry.py set --source 06-model --seg <segment-key> --model-id <id>` |
| 1.5 重建输出 | `outputs/toporetarget-human-pilot-20261026/viewer/computed/{segment}/015-reconstruct/<range>/model/<hash>/descriptor.json` 及其网格 | `python nodes/15/entry.py reconstruct --source 15-output --seg <segment-key> --source-seg <segment-key> --start <seconds> --end <seconds>` |

1.5 会把当前模型写入 `manifest-015-object-model.json`，02 此后从该清单读取。默认来源由 `node.json` 定义，初始值为 `15-output`。没有完成的重建时显示缺少输出。选用已有重建可执行 `python nodes/15/entry.py resolve --seg <segment-key> --source 15-output`，此操作无需启动重建。06 的模型资产可由原工作区或单独的已授权模型包提供。6 号占位节点的 UI 之外，1.5 可读取该模型库。

选取已登记模型只读取本地数据。工作台的重建使用本地 GPU，重建子进程分别用 `ego-gpu` 和 `ego-recon`。配置已具备许可的 [Point2Pose](https://github.com/tzuyuan/point-to-pose)、[TapNet](https://github.com/google-deepmind/tapnet)、[SAM 2 Real-Time](https://github.com/Gy920/segment-anything-2-real-time)、[LightGlue](https://github.com/cvg/LightGlue) 与各自的模型，并安装 02 的视觉依赖。
