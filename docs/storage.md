# 数据和代码的位置

把仓库和数据放在两个目录。默认数据工作区是仓库同级、目录名加 -data。用 EGO_DATA_WORKSPACE，或者复制 configs/data-layout.json.example 为 configs/data-layout.json 后改 dataWorkspace，可切换数据目录。

数据工作区保留相对结构。例如原始录制在 outputs/capture-station/sessions，录制的节点结果在相同 outputs 路径下的 viewer/computed。06 已配置的模型库资产由数据工作区的 viewer/objects07 存放。仓库中历史同名的 outputs 路径放前端和计算源码。

EGO_RUNTIME_ROOT 指向 Python 环境所在的 runtime 目录。模型权重由 EGO_MODELS_ROOT 指定，默认是 runtime/models。按需复制 configs/models.json.example 为模型目录里的 models.json，再补齐有权使用的模型文件。采集页可配置录制根。临时文件、缓存、日志和备份从此根的数据分层取得。
