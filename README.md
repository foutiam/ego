# Ego · 交互数据工作台

用头戴双目和手套录制、整理并交付片段。可选 EXO 可以来自固定相机或单独录制的手机。采集和工作流 01 共用整理好的双目缓存。

## Windows 快速开始 · 仅采集和 01

1. 安装 [Miniforge](https://github.com/conda-forge/miniforge/releases)，在其终端进入解压后的仓库。PowerShell 中运行以下命令。数据默认存到解压目录内的 local-data，也可以换成自己的文件夹。
2. 安装 CPU 采集环境。它提供录制、QR 对时、QC、选段和工作流 01，随即可用。

```powershell
$env:EGO_CODE_ROOT = (Get-Location).Path
$env:EGO_DATA_WORKSPACE = Join-Path $env:EGO_CODE_ROOT 'local-data'
$env:EGO_CONDA = (Get-Command conda.exe).Source
python envs/build.py ego-capture
```

3. 第一次用时复制两份模板。把手套 SDK、双目标定以及本机设备选择填入工作台的设备页面。以后打开时继续使用自己的本地配置。

```powershell
if (!(Test-Path code/ego_capture/capture_config.json)) {
  Copy-Item capture/configs/capture_config.json.example code/ego_capture/capture_config.json
}
if (!(Test-Path outputs/toporetarget-human-pilot-20261026/viewer/local-service/service-config.json)) {
  Copy-Item capture/configs/service-config.json.example outputs/toporetarget-human-pilot-20261026/viewer/local-service/service-config.json
}
$python = Join-Path $env:EGO_CODE_ROOT 'runtime/envs/ego-capture/python.exe'
& $python -B scripts/serve_project_reviews.py
```

4. 打开 [Ego 工作台](http://localhost:8793/)，进入「采集与处理」。按下面五步操作。详细按钮和标定方法见 [采集 SOP](capture/README.md)。

| 步骤 | 要做的事 |
| --- | --- |
| [00 设备与标定](capture/README.md#00-设备与标定) | 确认物理左右目，检查手套桥接和触觉，设置视触与手形时间档案。头戴双目标定先于腕部校正。用 EXO 时准备同一块桌面板及对应内参。 |
| [01 录制](capture/README.md#01-录制) | 选择视频和手套输入，核对实时画面。需要时校正腕部标签关系与安装位置。点「开始录制」，完成后点「停止并保存」。 |
| [02 导入与复核](capture/README.md#02-导入与复核) | 有独立 EXO 原片就导入，在诊断中核对二维码对时和桌面配准。 |
| [03 整理与验收](capture/README.md#03-整理与验收) | 为这条录制运行 QC。检查双目回放、手套、对时和定位，完成后点「去选段」。 |
| [04 选段与交接](capture/README.md#04-选段与交接) | 用滚轮和分段手柄复核动作，登记所选片段，再到物理交互工作流 01 查看。 |

## 操作截图

[查看按步骤排列的 00–04 截图与操作说明](capture/README.md)。下面是录制 **016** 的 04 页面。双目、EXO 和触觉曲线随同一条时间轴回放，已交接的片段也标在时间轴上。

![04 选段与交接的多视角回放和编辑时间轴](capture/images/04-timeline.png)

## 按需安装处理节点

已交付的 01 可以直接查看。要继续物体和手部处理，按需要安装 02、03、1.5 或 06。04 提供 Isaac Sim 环境说明，05 是后续占位。[各节点的版本、官方来源、获取位置和验证命令](docs/envs.md) · [数据位置](docs/storage.md) · [完整节点图](pipeline.json)

在没有设备的电脑上，用采集环境运行下列命令可以演练合成双目和双手触觉从录制到 01 的流程。演练数据使用独立目录。

```powershell
& $python -B scripts/smoke_capture_only.py
```

## 发布维护

工作台集成目录是源码来源。用 [导出器](scripts/export_from_ego.py) 和已复审 [导出清单](scripts/export_recipe.json) 刷新采集分支。每次先验证独立目录的安装和交付。真实录制、站点档案、权重和运行环境均保存在本地。第三方内容的单独获取方式见 [许可清单](LICENSE-THIRD-PARTY.md)。
