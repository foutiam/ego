# 按需安装环境

采集、QR 对时、QC、选段和工作流 01 使用 ego-capture。Windows 的验收配置使用 Python 3.11.18、OpenCV Contrib 4.11、PyAV 15.1 和 NumPy 1.26。腕部标签使用 OpenCV。需要视觉手部预览时，环境里的 MediaPipe 在 CPU 上运行。相机和手套由设备 SDK 或串口输入。安装步骤见 [快速开始](../README.md) · [Miniforge](https://github.com/conda-forge/miniforge/releases)

从仓库根目录执行以下命令可以查看已安装环境和节点描述。

```powershell
python scripts/check_pipeline.py
python scripts/check_envs.py
```

## 处理节点

先完成 01 的交付，再按需装下面的环境。各锁文件位于 envs 下。模型目录默认是 runtime/models，可以在当前终端用 EGO_MODELS_ROOT 覆盖。上游代码放进表中指定的 third_party 子目录。请从作者提供的位置获取自己有权使用的权重。随库的许可与来源说明见 [第三方清单](../LICENSE-THIRD-PARTY.md)。

| 节点 | 环境及版本 | 安装后检查 |
| --- | --- | --- |
| 01 片段输入 | ego-capture · Python 3.11.18。无模型权重。录制按 QC 的双目缓存、触觉和 01 交付读取。 | 用 ego-capture 运行 python scripts/smoke_capture_only.py，再在工作流 01 打开自己的已交付片段。 |
| 02 物体跟踪 | ego-main · Python 3.11.18 调度；ego-gpu · Python 3.10.20 / PyTorch 2.7 + CUDA 12.8 感知；ego-recon · GTSAM 4.3 图优化。 | 各环境在 python scripts/check_envs.py 中通过后，用 ego-main 运行 python nodes/02/entry.py --help，加载自己的 01 和 06 模型后先试一个片段。 |
| 03 骨架与手型 | ego-main · Python 3.11.18。EMF／FABRIK 和触觉取 01 及录制内的 SDK 数据。只有 MANO 方法需要手部模型和对应的额外权重。 | 用 ego-main 运行 python nodes/03/entry.py --help，先用自有录制核对 EMF、腕部和对应时间。 |
| 1.5 物体建模 | 用 06 模型只读已有模型；Point-to-Pose 重建使用 ego-recon · Python 3.11.18，以及 ego-gpu 的双目深度、分割和位姿环境。 | 用 ego-main 运行 python nodes/15/entry.py --help；先用 06 的已导入模型做一次片段选择。 |
| 06 模型库 | 公制 OBJ、STL、PLY、GLB、GLTF、OFF。有 CPU 可用的 Trimesh 即能导入和绑定。现有入口默认复用 ego-gpu 的 Python，纯建库可以为 fpose-gpu 指定单独的 CPU 环境。 | 用采集环境运行 python nodes/06/entry.py --help，再导入一份自己的模型。 |
| 04 物理还原 | Isaac Sim 6.1.0 可选。本分支保留工作台节点占位。 | 按下方指令单独检查本机 Isaac Sim。 |
| 05 动作重定向 | 保留框架和占位。 | 安装本分支时无需准备环境。 |

### 02 感知与跟踪

- SAM 2.1 Base Plus 默认放在 models 根下的 sam2.1 目录，文件 sam2.1_hiera_base_plus.pt。权重和代码按 Apache-2.0 获取。开放词汇检测使用 Grounding DINO Base 的本地模型目录 grounding-dino-base，登记的 safetensors 版本见第三方清单。[Meta SAM 2](https://github.com/facebookresearch/sam2#model-description) · [官方 Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- FoundationStereo 的研究版使用上游 23-51-11 或 11-33-40。源码目录为 third_party/FoundationStereo-main。对应配置和 model_best_bp2.pth 带该版本子目录放在模型根的 foundation-stereo 目录。FoundationPose 源码位于 third_party/FoundationPose-main，refiner 和 scorer 走该项目的 weights 目录。遵守 NVIDIA 各自的研究许可；商用模型获取方式按 NVIDIA 文档。[FoundationStereo](https://github.com/NVlabs/FoundationStereo#model-weights) · [FoundationPose](https://github.com/NVlabs/FoundationPose)
- 运行 python envs/build.py ego-main、python envs/build.py ego-gpu、python envs/build.py ego-recon。Windows 的 nvdiffrast 构建用 Visual Studio Developer 终端和 CUDA 12.8 工具链。先运行 scripts/check_envs.py，再在工作台选择一条已交付的 01 片段。

### 03 手部与 1.5 重建

- 03 的基础 EMF／FABRIK 读双目标定、已绑定的腕部档案及 SDK 样本。用 MANO 方法时从 MANO 官方渠道获取对应手的模型，默认目录为 runtime/models/mano。按照上游许可保存原模型，并按安装说明查验。厂商手套 SDK 由设备方提供，保存在用户自行选择的位置。[MANO 官方](https://mano.is.tue.mpg.de/)
- 1.5 的重建依赖按锁安装。上游代码目录依次是 third_party/point-to-pose、third_party/sam2-rt、third_party/tapnet 和 third_party/LightGlue。TAPNet / SuperPoint 需要各自上游提供的检查点。共用 SAM 2.1 和 FoundationStereo 按 02 的位置准备。先查看构建所需的源码与许可，再执行 python envs/build.py ego-recon。[Point-to-Pose](https://github.com/tzuyuan/point-to-pose) · [TAPNet](https://github.com/google-deepmind/tapnet) · [LightGlue](https://github.com/cvg/LightGlue)
- 06 可用同版本 NumPy 与 Trimesh 5.2.2 单独运行。若只准备 CPU 建库，在自己的 Conda 环境装 Trimesh 和 NumPy，将当前终端的 EGO_ENV_FPOSE_GPU 设置为那个环境解释器，再从工作台导入自己的网格。安装完整 ego-gpu 后可以撤销这个本机覆盖。[Trimesh](https://github.com/mikedh/trimesh)

### Isaac Sim 6.1.0 独立检查

从 NVIDIA 下载 6.1.0 Workstation 包。解压到自己选择的路径，把 EGO_ISAAC61_ROOT 指向含 python.bat（Windows）或 python.sh（Linux）的那一层。先按 NVIDIA 要求核对兼容的 GPU、驱动和许可证。[下载与安装](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/index.html) · [Workstation 与兼容性检查](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/install_workstation.html)

```powershell
$env:EGO_ISAAC61_ROOT = (Resolve-Path 'your/isaac-sim-6.1.0').Path
& (Join-Path $env:EGO_ISAAC61_ROOT 'python.bat') -c "from isaacsim import SimulationApp; app=SimulationApp({'headless':True}); app.update(); app.close(); print('Isaac Sim 6.1 headless OK')"
```

Linux 用安装目录下的 python.sh 运行相同的 Python 命令。个人路径和其他计算环境可在当前终端通过 EGO_RUNTIME_ROOT、EGO_ENV_EGO_MAIN、EGO_ENV_EGO_GPU 和 EGO_ENV_EGO_RECON 单独设置。
