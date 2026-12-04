# 导出验收

检查工作树和 Git 历史里的敏感信息，再准备发布。路径基准是独立克隆加空白数据工作区。

1. 运行 python scripts/check_envs.py。该检查只做 CPU 导入和一个小的 NumPy 运算。
2. 运行 python scripts/check_input_resolution.py。可附登记片段标识以核对真实交付的文件引用。空数据目录只检查导入布局。
3. 运行 python scripts/remote_release.py --check，检查默认方法发布清单和内容哈希。
4. 在平台允许并按操作手册完成软件和设备准备后，再从采集页做后续设备测试和单片段验收。
