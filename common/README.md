# 共享运行框架

- [数据路径](data_root.py) 负责计算根、数据根、模型和环境。
- 已有 Python 入口通过 scripts/data_root.py 读取同一个模块。
- [环境](../docs/envs.md)、[远端派发](../docs/remote.md)与[验收](../docs/verification.md)适用于采集和交付节点。
