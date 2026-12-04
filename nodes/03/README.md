# 03 · 手部与触觉

在 `ego-main` 用 01 交付生成两类 30 Hz 结果。

- `hand03_touch_fast` 生成快速触觉 `contact30`，在首次计算 02 前先生成。
- `human_emf_tip_ik` 生成手部结果，默认从 01 交付的网格、腕姿与 EMF 样本出发。

工作台支持远端优先。直接本地计算用 `python nodes/03/entry.py --segment <segment-key> --method <method>`。录制绑定的标定和触点映射随数据工作区准备。
