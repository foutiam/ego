# 01 · 片段交付

在采集页整理录制并登记片段。01 读取数据工作区中的原始录制、标定、时间戳和触觉，写出 `manifest-01-delivery.json`。它记录输入端口和每帧采样依据，供后续节点复用。

在仓库根运行 `python nodes/01/entry.py <segment-key>` 检查交付，添加 `--write` 可生成交付清单。使用 `ego-main`。远端计算从已生成的交付读取输入。
