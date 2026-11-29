# Ego 采集与处理

用头戴双目和触觉手套录制一段动作，整理后在工作台回放、选段，再送入 **物理交互工作流 → 01 片段输入**。固定相机或手机 EXO 可按需加入。

[第一次录制前](#第一次录制前) · [完成一次录制](#完成一次录制) · [整理并送入工作流](#整理并送入工作流)

## 第一次录制前

1. **安装并打开工作台。** 从 GitHub 下载并解压，或克隆仓库。按下面对应系统的步骤启动。浏览器打开终端显示的「采集工作台」，默认地址为 <http://127.0.0.1:8793/ego-capture/>。
2. **确认设备。** 接上头戴双目和手套，进入 **00 设备与标定**。遮住一只镜头，观察哪一路变暗，再保存物理左右目。需要手套骨架时，按设备页提示完成手套标定。
3. **确认保存目录。** 默认保存在项目文件夹的 `recordings/`。要换位置，在 **01 录制 → 设备、路径与会话导入 → 录制保存位置** 选择自己的目录。录制、导入、导出和 EXO 档案目录可分别设置。保存路径配置后，在未录制时重启采集服务。
4. **准备 EXO（可选）。** 用电脑直连的相机可在实时录制页选来源。独立拍摄可用手机，录完在 02 导入原片。需要把 EXO 对到桌面坐标时，在 **00 → EXO 桌面标定与内参** 下载同一张 ChArUco 板，按 100% 打印并填实测格长。已有匹配的镜头内参就用 **添加内参 JSON**。也可用正式录制的镜头、倍率、方向和分辨率，从不同远近和角度拍一段标定板，再点 **从录像求内参** 保存档案。

<details>
<summary>Windows 安装与启动</summary>

使用 Windows x64 和 Python 3.11。在 GitHub 点 **Code → Download ZIP**，解压后在 README 所在文件夹打开 PowerShell。[Python Windows 下载](https://www.python.org/downloads/windows/)

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs\ego-capture-requirements.txt
.\.venv\Scripts\python.exe scripts\serve_ego_capture.py
```

</details>

<details>
<summary>macOS 安装与启动</summary>

使用 Apple Silicon Mac 和 Python 3.11。连接设备后允许终端访问相机。在下载或克隆的项目目录运行以下命令。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r configs/ego-capture-macos-requirements.txt
cp configs/ego-capture.macos-matrixhand.example.json capture.local.json
mkdir -p recordings/calibration
cp configs/world-space-left.example.json recordings/calibration/world-space.json
./start-macos.command
```

已有工作站保留自己的 `capture.local.json` 和 `recordings/`，跳过示例配置的复制步骤。MatrixHand 原生 SDK 和设备配置见 [macOS 部署指南](docs/MACOS_STATION.md)。

</details>

![00 的标定板预览和 EXO 内参入口](docs/capture-images/00-board-and-intrinsics.png)

## 完成一次录制

1. 进入 **01 录制**，点 **开始录制** 打开实时预览。
2. 在相机画面下选对应来源，确认左右目和启用的 EXO 都有画面。活动手指，确认手套读数有变化。无信号时点 **刷新设备**，再重选视频来源或手套串口。两只手套分别选不同的串口。
3. 保留默认录制名称或输入自己的名称，再点实时页里的 **开始录制**。动作完成后点 **停止并保存**，到 **02 导入与复核** 继续。

![01 录制目录右侧的「开始录制」打开实时预览](docs/capture-images/01-start-recording.png)

- **任务前后做视触校准。** 如果启用了此选项，用戴手套的手在镜头能看清的位置短促按一下物体。松开后点 **开始任务**，完成正式动作后点 **结束任务**，再试触一次并保存。试触供 02 复核，04 选段使用正式任务区间。公开版的这项复核使用左手触觉。
- **独立 EXO 对时。** 固定机位和桌面标定板。打开 **同步二维码**，让头戴双目与 EXO 在录制首尾各拍清同一个持续更新的屏幕。保存 EXO 的原始 MP4／MOV。首次仅用双目和手套时可跳过此步骤。

<details>
<summary>在手机上打开同步二维码</summary>

让手机和电脑连同一 Wi‑Fi。用 `ipconfig`（Windows）或系统网络设置（macOS）找到电脑在该网络的 IPv4 地址。停下当前采集服务，用 `--qr-bind` 指定该地址后重启。把下面的示例地址换成自己的，再用手机打开终端显示的「手机二维码」链接。

```powershell
.\.venv\Scripts\python.exe scripts\serve_ego_capture.py --qr-bind 192.168.1.23
```

```sh
./start-macos.command --qr-bind 192.168.1.23
```

首尾各拍清约 5–10 秒，两次有效观察尽量相隔至少 10 秒。手机作为 EXO 时，可让电脑或另一块屏幕显示二维码。

</details>

## 整理并送入工作流

### 02 导入与复核

- **有独立 EXO 原片。** 点 **导入 EXO 录像** 并选择一个或多个文件。工作台尝试二维码对时和桌面标定。需要时可在「选择已保存的相机内参」选用 00 的档案。在「对时报告与诊断」点时间轴标记，可看识别到二维码或标定板的帧。
- **有任务前后试触。** 在「任务前」和「任务后」分别找到画面里的首次接触帧，与触觉起点对照后点 **确认对帧**。看不清可以换视角，或点 **跳过本段**。
- 点 **去整理**。两项都跳过时，也可继续整理双目和手套数据。

![02 的 EXO 导入和诊断，蓝绿色为二维码，黄色为标定板](docs/capture-images/02-import-and-diagnostics.png)

### 03 整理与验收

点 **开始整理**。这一步应用复核结果，生成回放和选段所需的数据。完成后点 **去选段**。有异常时展开「整理详情」，按提示回 02 补充资料。

![03 完成整理后显示「去选段」](docs/capture-images/03-processed.png)

### 04 选段与交接

1. 用共享时间轴查看双目、已对时的 EXO 和触觉。标为「原片预览 · 未对时」的 EXO 可以单独播放。
2. 有录制分段时，在「复查范围」选择要交接的一段。也可以展开 **自选区间与送入工作流**，在动作开头点 **设当前时间为起点**，在动作结束点 **设当前时间为终点**，填写片段名并点 **应用选区** 预览。
3. 点 **加入工作流**，然后到 **物理交互工作流 → 01 片段输入** 选中刚登记的片段，检查双目回放与触觉曲线。公开版提供工作流的 01 片段输入。

![04 多视角回放与共享时间轴](docs/capture-images/04-multiview.png)

要把原始会话交给另一台电脑，在 04 的「录制文件」点 **导出完整原始录制 ZIP**。接收者解压后，把含 `metadata.json` 的整个会话文件夹复制到 **01 录制 → 设备、路径与会话导入 → 导入已有 Ego 会话** 显示的目录，再在自己的工作台整理和选段。

## 校验与参考

<details>
<summary>常见问题</summary>

| 现象 | 怎么处理 |
| --- | --- |
| 双目或手套无信号 | 在 01 点击「刷新设备」，重选对应来源。Windows 可在设备管理器核对 COM 号。 |
| 手机二维码打不开 | 核对是否连到同一 Wi‑Fi，手机打开的是绑定该网络的二维码链接。端口冲突时可用 `--port 8873 --qr-port 8875`。 |
| EXO 未对时 | 在 02 检查是否拍清同一屏幕的首尾时间码。有共同可见的接触动作时，可在回放里抽查。 |
| EXO 看到桌面板但没有定位 | 在 02 检查识别帧。确认板格长、镜头、分辨率和裁切，再选匹配内参。空间标定留出误差要求 RMS ≤ 3 px。 |
| 视触时间需要核对 | 复核时比较上一帧未接触和当前帧首次接触。任务前后均有效时，整理会在正式任务区间应用两端估计的延迟，并保留原始触觉值和时间。 |

</details>

<details>
<summary>无硬件演练与采集参考</summary>

### 无硬件演练

```powershell
.\.venv\Scripts\python.exe scripts\make_ego_capture_demo.py
.\.venv\Scripts\python.exe scripts\serve_ego_capture.py --config demo-station/capture.demo.json --offline --port 8873
```

打开合成会话 `demo-cup-001`。在 02 导入演练目录的 `recordings/exo-inbox/exo1-task.mp4`，查看扫描进度和检测时间轴。可在 02 选择演练预装的 `exo1-lens.json`，观察重新扫描后的桌面标定结果。去 04 把 `5` 至 `13` 秒命名为 `demo-pick-place`，加入工作流并检查回放。

### 采集参考

- Ego-Exo4D 让多路相机独立录像后用首尾动态二维码对齐。[采集协议](https://doi.org/10.1007/s11263-025-02557-6) · [逐相机对时文件](https://docs.ego-exo4d-data.org/data/takes/)
- TouchScale 用录像复核触觉响应和噪声。[论文 §3.2 与 §8](https://arxiv.org/html/2610.10288v1#S8)
- HOT3D 使用 ChArUco 标定并用独立动捕建立位姿参考。[采集与标定附录](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Banerjee_HOT3D_Hand_and_CVPR_2025_supplemental.pdf)

</details>

<details>
<summary>固定 EXO 双目、MatrixHand 与世界系</summary>

实时坐标视图在 <http://127.0.0.1:8793/ego-capture/world.html?low-latency=1>。固定 EXO 双目追踪手背 AprilTag，手指姿态来自手套 SDK。头戴双目可用同一桌面板定位，IMU 辅助更新朝向。

### 已接入的设备与功能

| 通道 | 当前适配 | 说明 |
| --- | --- | --- |
| EGO 头戴 | GILABS-GTkAIMHC；双路 1920×1080 HEVC；四元数与原始 IMU | 保存原始 USB 流和 MCAP；桌面板视觉定位 + IMU 朝向辅助；不积分加速度估计平移 |
| 固定 EXO | DECXIN UVC，macOS AVFoundation；4000×1200 合帧，30 fps 模式 | 跳过前 160 列，两目各 1920×1200；多视角双目标定、桌面锁定、手背块定位 |
| 新款手套 | MatrixHand QN 织物协议，1.5 Mbaud，约 120 Hz | 593 字节帧、460 压感槽位、五指 EMF；Mac 原生 QnBot SDK 2.0.0 输出 25 点 wrist_local 骨架 |
| 实时显示 | EXO 手骨与 EGO 相机视锥处于同一桌面世界系 | SSE 最新状态、原分辨率 ROI、独立进程位姿求解、有界丢帧保持；cam0 视觉手部关键点默认关闭 |
| 录制与整理 | 原始流、EXO 视频及时间 CSV、骨架和世界位姿 JSONL | 保留原始数据与有效性标记；支持工作台回放、选段和导出 |

新手套已验证的是左手 QN 织物组合；不据此宣称支持其他 MatrixHand 产品或完成右手世界系实机验证。原有双手串口录制流程仍保留。压力目前是原始计数，未标定为牛顿或帕斯卡。

用固定 DECXIN EXO 时，在「实时 EXO 相机」把设备分配给 EXO 1。MatrixHand QN 使用示例配置中的 `matrixhand_v1` 协议，戴好手套后在 00 按提示做个人姿势标定。重新佩戴后可重做标定。EXO 拔插后先重选来源，仍无画面时在未录制状态重启服务，再重新锁定桌面坐标。

### 建立桌面世界系

1. 使用项目生成的 **8×5 ChArUco 板（DICT_4X4_50）**，填入实测格长。本工作站为 **34 mm**；其他打印件须重新量取，不能套用数值。
2. 在世界系页面保存板参数，采集不同距离、位置和倾角的双目样本，再计算双目标定。可以固定板、移动整台 EXO；两只镜头之间的相对位置必须不变。单个静止视角不能完成从零开始的双目标定。
3. 将 EXO 和桌面板固定到使用位置，两目清晰看到板后点击「锁定桌面坐标」。系统要求连续稳定观测；服务重启或 EXO 重连后重新锁定。
4. 左手块按顶面 ID 1、拇指侧 ID 2、指尖侧 ID 3、小指侧 ID 4、腕侧 ID 5 安装；独立腕贴 ID 6 不并入这个刚体。顶面黑框 48 mm、侧面 35 mm，壳体 60×60×45 mm。见 [打印 PDF](assets/calibration/left-block-print-a4.pdf) 与 [安装指南](assets/calibration/left-block-installation.png)。
5. 在「手骨架安装对齐与粗量预览」填写块到 SDK 腕原点的安装变换。示例配置默认只显示块；本次粗量预览使用平移 `[20, 0, 60]` mm、零旋转，其中侧偏、旋转及腕原点对应关系尚未验证。选择粗量预览并注明假设，不能勾成已核实。
6. 如需头戴定位，启用 EGO 和 IMU 辅助，使同一桌面板进入头戴两目视野，缓慢转头、点头完成旋转方向核对。丢板后最多辅助 5 秒朝向，位置保持并明确标为无效；它不是完整 VIO。

桌面原点是板的印刷左上外角，X 向印刷右侧、Y 向印刷上侧、Z 离开板面，单位米。板或相机移动后重新锁定；板不可见时无法自动判断固定相机是否被碰动。完整测量说明、误差门限及录制语义见 [世界系标定文档](docs/WORLD_SPACE_CALIBRATION.md)。

### 延迟与时间同步现状

**全系统从动作到屏幕稳定低于 30 ms 的目标尚未通过验收。** 2026-11-27 的 30 秒稳定视野测试得到以下结果；当时未录制，EGO 未持续有效视觉定位，不能代表三路满负载：

| 本机软件链路指标 | 中位数 | P95 |
| --- | ---: | ---: |
| EXO 帧接收到世界位姿完成 | 8.90 ms | 16.77 ms |
| 手套 SDK 输入提交到客户端 | 7.17 ms | 11.62 ms |
| EXO 腕部测量接收到客户端时的数据年龄 | 26.40 ms | 44.94 ms |

这些数值不包含设备采样/曝光前后的缓存和真实屏幕扫描。显示层组合最新手指姿态与最近的 EXO 腕位姿，属于异步显示；录制与普通状态 API 保留相机时刻配对。测量定义、其他负载下的结果和复测方法见 [延迟文档](docs/LOW_LATENCY.md)。

时间同步与显示延迟分开评价：

| 层级 | 已实现 | 尚未验收的部分 |
| --- | --- | --- |
| EGO 两目 | 按设备时间戳配对；一次 6 秒样本的帧信息时间差 P95 为 8 μs | 实际曝光同步误差 |
| EGO 相机与 IMU | 同一设备时间域，应用设备自报偏移（本机约 +2.799 ms） | 这是补偿值，不是残余同步误差；曝光中点偏移含义仍待确认 |
| EXO 两目 | 同一 UVC 合帧 | 左右实际曝光时差 |
| EXO 与手套 | 按主机时间最近邻配对；一次 6 秒样本的时间差 P95 为 4.01 ms | 比较的是解码帧到达与 SDK 输入提交时间，不是物理采样时间 |
| EGO 与 EXO/手套 | 各自保留设备/主机时间戳供复核 | 跨设备采样偏移、时钟漂移及硬件同步精度 |

5 ms 的 EGO 配对门限和 50 ms 的手骨配对门限都是有效性阈值，不能当作同步精度。另一次原始流诊断中，EGO 视频包降至每眼约 1 Hz、帧信息仍约 30 Hz；该问题出现在本机解码之前，仍待厂家推流协议确认。以上均为历史实测，当前是否连接以工作台状态为准。

### 数据与验证

本机配置、个人标定、录制、日志、SDK 文件和虚拟环境保留在本机；Git 忽略 `capture.local.json`、`recordings/`、`runtime/` 和 `.venv/`。仓库包含源代码、示例配置、左手块打印资料及小型协议测试夹具。新机器须重新连接并标定，不能靠克隆仓库获得本机标定档案。

```sh
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q tests
node --test tests/test_world_display.cjs
# 需要采集服务运行；结果为本机软件时间，不是动作到屏幕延迟
.venv/bin/python scripts/benchmark_world_latency.py 30 runtime/latency-report.json
```

最近回归：62 项 Python 测试、6 项前端测试通过。硬件回读、独占串口诊断和依赖注意事项见 [MACOS_STATION.md](docs/MACOS_STATION.md)。

</details>
