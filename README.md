# Ego 采集、标定与世界系可视化

连接 EGO 头戴双目与 IMU、固定 DECXIN EXO 双目和 MatrixHand 手套，完成原始录制、标定、回放、选段与实时世界系显示。支持原有 Windows 采集流程；新增 macOS / Apple Silicon 实机适配。

手骨的世界位置由**固定 EXO 双目**追踪手背 AprilTag 块得到，手指姿态来自手套 SDK 的 25 点骨架。EGO 两目通过同一桌面板定位头戴自身，IMU 辅助更新朝向。当前为实时运动学可视化，尚未实现接触力或刚体动力学仿真。

## 已接入的设备与功能

| 通道 | 当前适配 | 说明 |
| --- | --- | --- |
| EGO 头戴 | GILABS-GTkAIMHC；双路 1920×1080 HEVC；四元数与原始 IMU | 保存原始 USB 流和 MCAP；桌面板视觉定位 + IMU 朝向辅助；不积分加速度估计平移 |
| 固定 EXO | DECXIN UVC，macOS AVFoundation；4000×1200 合帧，30 fps 模式 | 跳过前 160 列，两目各 1920×1200；多视角双目标定、桌面锁定、手背块定位 |
| 新款手套 | MatrixHand QN 织物协议，1.5 Mbaud，约 120 Hz | 593 字节帧、460 压感槽位、五指 EMF；Mac 原生 QnBot SDK 2.0.0 输出 25 点 wrist_local 骨架 |
| 实时显示 | EXO 手骨与 EGO 相机视锥处于同一桌面世界系 | SSE 最新状态、原分辨率 ROI、独立进程位姿求解、有界丢帧保持；cam0 视觉手部关键点默认关闭 |
| 录制与整理 | 原始流、EXO 视频及时间 CSV、骨架和世界位姿 JSONL | 保留原始数据与有效性标记；支持工作台回放、选段和导出 |

新手套已验证的是左手 QN 织物组合；不据此宣称支持其他 MatrixHand 产品或完成右手世界系实机验证。原有双手串口录制流程仍保留。压力目前是原始计数，未标定为牛顿或帕斯卡。

## macOS 快速开始

使用 Apple Silicon Mac、Python 3.11；连接设备后允许启动终端/应用访问相机。首次安装：

```sh
git clone https://github.com/foutiam/ego.git
cd ego
python3.11 -m venv .venv
.venv/bin/python -m pip install -r configs/ego-capture-macos-requirements.txt
cp configs/ego-capture.macos-matrixhand.example.json capture.local.json
mkdir -p recordings/calibration
cp configs/world-space-left.example.json recordings/calibration/world-space.json
./start-macos.command
```

以上复制步骤用于新部署。更新已有工作站时保留自己的 `capture.local.json` 和 `recordings/`，不要覆盖个人标定或设备档案。也可按 [macOS 部署记录](docs/MACOS_STATION.md) 用 `uv` 重建环境。

- 采集与处理：<http://127.0.0.1:8793/ego-capture/>
- 世界系可视化：<http://127.0.0.1:8793/ego-capture/world.html?low-latency=1>
- 停止服务：启动终端中按 Ctrl+C。只运行一个采集服务，避免争用相机和串口。

在采集页的「实时 EXO 相机」将 DECXIN 分配给 EXO1；设备以稳定 uniqueID 保存，不依赖临时相机编号。新手套使用 `glove_protocol: matrixhand_v1`，骨架桥使用当前 Python 环境中的原生 SDK，不需要运行 Linux SDK 二进制。戴好手套后，在 **00 设备与标定 → 左手手套** 按提示完成个人姿势标定；重新佩戴后重新标定。

若 EXO 拔插后仍无画面，先重选来源；仍卡住时，在未录制的情况下停止并重启服务。恢复画面后重新锁定桌面坐标。

## 建立桌面世界系

1. 使用项目生成的 **8×5 ChArUco 板（DICT_4X4_50）**，填入实测格长。本工作站为 **34 mm**；其他打印件须重新量取，不能套用数值。
2. 在世界系页面保存板参数，采集不同距离、位置和倾角的双目样本，再计算双目标定。可以固定板、移动整台 EXO；两只镜头之间的相对位置必须不变。单个静止视角不能完成从零开始的双目标定。
3. 将 EXO 和桌面板固定到使用位置，两目清晰看到板后点击「锁定桌面坐标」。系统要求连续稳定观测；服务重启或 EXO 重连后重新锁定。
4. 左手块按顶面 ID 1、拇指侧 ID 2、指尖侧 ID 3、小指侧 ID 4、腕侧 ID 5 安装；独立腕贴 ID 6 不并入这个刚体。顶面黑框 48 mm、侧面 35 mm，壳体 60×60×45 mm。见 [打印 PDF](assets/calibration/left-block-print-a4.pdf) 与 [安装指南](assets/calibration/left-block-installation.png)。
5. 在「手骨架安装对齐与粗量预览」填写块到 SDK 腕原点的安装变换。示例配置默认只显示块；本次粗量预览使用平移 `[20, 0, 60]` mm、零旋转，其中侧偏、旋转及腕原点对应关系尚未验证。选择粗量预览并注明假设，不能勾成已核实。
6. 如需头戴定位，启用 EGO 和 IMU 辅助，使同一桌面板进入头戴两目视野，缓慢转头、点头完成旋转方向核对。丢板后最多辅助 5 秒朝向，位置保持并明确标为无效；它不是完整 VIO。

桌面原点是板的印刷左上外角，X 向印刷右侧、Y 向印刷上侧、Z 离开板面，单位米。板或相机移动后重新锁定；板不可见时无法自动判断固定相机是否被碰动。完整测量说明、误差门限及录制语义见 [世界系标定文档](docs/WORLD_SPACE_CALIBRATION.md)。

## 延迟与时间同步现状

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

## 数据与验证

本机配置、个人标定、录制、日志、SDK 文件和虚拟环境保留在本机；Git 忽略 `capture.local.json`、`recordings/`、`runtime/` 和 `.venv/`。仓库包含源代码、示例配置、左手块打印资料及小型协议测试夹具。新机器须重新连接并标定，不能靠克隆仓库获得本机标定档案。

```sh
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q tests
node --test tests/test_world_display.cjs
# 需要采集服务运行；结果为本机软件时间，不是动作到屏幕延迟
.venv/bin/python scripts/benchmark_world_latency.py 30 runtime/latency-report.json
```

最近回归：62 项 Python 测试、6 项前端测试通过。硬件回读、独占串口诊断和依赖注意事项见 [MACOS_STATION.md](docs/MACOS_STATION.md)。录制、整理、选段的原有 SOP 如下；工作流目前开放 01 片段输入，02–08 计算功能尚未发布。

## 采集与处理 SOP

第一次使用先试录一次拿起并放下物体，确认画面和触觉能一起回放。下方截图使用演练数据。安装步骤可在文末展开。

## 00 设备与标定

接上头戴双目和手套。确认左右目对应，活动手指，确认触觉有响应。第一次接入可在设备页保存左右目对应关系。

使用 EXO 时，在「EXO 桌面标定与内参」下载并打印同一张标定板。已有匹配档案时点 **添加内参 JSON**。手机可以按以下步骤生成自己的档案。

1. 使用与正式录制相同的镜头、方向和分辨率。录制时保持倍率一致。
2. 建议固定手机，把板移到画面中央和四周，改变远近并向不同方向倾斜。也可固定板，让手机从不同位置和角度拍。每个姿势停一下，确保图案清晰。
3. 在 00 点 **从录像求内参**，导入这一段原片。验收通过会保存 JSON，之后可在 02 选用或在 00 下载。[OpenCV ChArUco 标定说明](https://docs.opencv.org/3.4.5/da/d13/tutorial_aruco_calibration.html)

![00 的标定板和内参面板。右侧可以从标定录像求内参、导入已有 JSON 或下载档案。](docs/capture-images/00-board-and-intrinsics.png)

## 01 录制

打开实时录制页，确认两路画面正常、手套有数据，点 **开始录制**。拍完点 **停止并保存**，进入 02。

双手录制时，在实时页面把两个不同串口分给「左手」和「右手」。仅接右手时，把它的串口指定给右手即可。04 展开「事件标注」后可切换左右手原始压感。OpenXR 骨架和任务前后视触校准目前使用左手。

- **有独立 EXO。** 固定机位，把同一张标定板固定在桌面上。正常录制中拍到桌面板，首尾让各路相机拍到同一个持续更新的二维码。把原始 MP4／MOV 复制到电脑。
- **启用了任务前后视触校准。** 用戴手套的手在镜头前短按一次，松开后点 **开始任务**。做完动作点 **结束任务**，再短按一次后保存。

![01 录制入口。右侧的「开始录制」进入相机和手套预览。](docs/capture-images/01-start-recording.png)

## 02 导入与复核

- **EXO 录像（可选）。** 点 **导入 EXO 录像**，可以多选。系统立即扫描录像，尝试二维码对时和桌面标定。需要指定镜头内参时，展开「选择已保存的相机内参」。在「对时报告与诊断」点标记可查看识别帧和原片时间。
- **视触复核。** 来到「任务前」和「任务后」，各找出刚接触的画面与触觉开始上升的位置，再点 **确认对帧**。看不清时换视角或点 **跳过本段**。仅在录制时启用视触校准的会话中进行。

确认后点 **去整理**。中途离开时，可以从 01 的会话列表继续。

![02 的 EXO 导入入口和诊断时间轴。蓝绿色标记是二维码，黄色标记是桌面标定板。](docs/capture-images/02-import-and-diagnostics.png)

## 03 整理与验收

点 **开始整理**。这一步把 02 的选择应用到录制，生成供 04 回放和选段的数据。看到整理完成即可进入 04 检查回放。处理有异常时，展开详情查看原因，再按提示回到 02 补资料。

![03 整理完成后的状态，右侧可点击「去选段」。](docs/capture-images/03-processed.png)

## 04 选段与交接

双目和各路 EXO 在同一个区域回放。已对时的 EXO 跟随顶部时间轴。可在标为「原片预览 · 未对时」的画面内单独播放。

![04 的多视角回放。顶部是共享时间轴，下方直接展示双目、已对时的 EXO 和独立原片。](docs/capture-images/04-multiview.png)

在「自选区间与送入工作流」标记正式动作的起止并命名。点 **应用选区** 检查选段，再点 **加入工作流**。交接时，在「录制文件」中点 **导出完整原始录制 ZIP**。

<details>
<summary>安装与启动</summary>

需要 Windows x64、Python 3.11、匹配的头戴双目和左手手套。EXO 可用固定手机或相机。有多路相机时，准备一块能让各路拍到的二维码屏幕。[Python Windows 下载](https://www.python.org/downloads/windows/)

在 GitHub 点 **Code → Download ZIP**。解压后在 README 所在文件夹打开 PowerShell，运行以下命令。[仓库](https://github.com/foutiam/ego)

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs\ego-capture-requirements.txt
.\.venv\Scripts\python.exe scripts\serve_ego_capture.py
```

电脑打开终端显示的「采集工作台」，默认地址为 `http://127.0.0.1:8793/ego-capture/`。

若用另一台手机显示二维码，先让它和电脑连同一 Wi‑Fi。在电脑运行 `ipconfig` 找到对应网卡的 IPv4 地址，再用以下命令启动，将示例地址换成自己的。手机打开终端显示的「手机二维码」地址。

```powershell
.\.venv\Scripts\python.exe scripts\serve_ego_capture.py --qr-bind 192.168.1.23
```

</details>

<details>
<summary>保存目录、设备和素材设置</summary>

- **保存位置。** 默认写到解压目录下的 `recordings/`。在 **01 录制 → 设备、路径与会话导入 → 录制保存位置** 可修改录制位置，也能另设导入、导出及 EXO 档案位置。保存后等任务结束，按 Ctrl+C 停止服务，再运行相同的启动命令。旧会话仍可从原目录导入。已有工作站配置可用 `--config` 指定。
- **双目与手套。** 在 00 遮挡一只镜头，核对哪一路变暗。静置基线可在设备页录 3 秒。需要 OpenXR 骨架时，在「设备参数与校验状态 → 设置 EXO 与手套档案」选择配套运行环境的 `python.exe`，重启后按提示标定。历史会话或已有的 Ego `calibration.json` 可以在设备页查看。[QnBot 文档](https://docs.qnbot.com/zh-CN)
- **相机来源。** 电脑直连的 EXO 在实时录制页展开「实时 EXO 相机」，选择对应预览来源。独立 EXO 的电脑槽位保持「不使用」，拍完在 02 添加原片。复制时保留原始帧时间戳。
- **二维码。** 各相机可依次拍同一个持续更新的页面。建议首尾各拍清 5–10 秒，两次有效观察间隔至少 10 秒。用手机拍 EXO 时，可用电脑或另一块屏幕显示码。
- **EXO 桌面坐标。** 在 00 下载 ChArUco 板，按 100% 打印。默认格长 25 mm，实物刻度有差异就在 00 保存实测值。每路相机用同一张固定板，保持镜头、分辨率和裁切一致。固定单视角通常需要匹配内参，只有画面中有足够视角变化时才能从录像估计内参。

</details>

<details>
<summary>检查结果与处理异常</summary>

| 现象 | 检查方法 |
| --- | --- |
| 双目或手套无信号 | 在 01 的设备预览下重选来源。用 Windows 设备管理器查看正确的 COM 号。 |
| 手机二维码打不开 | 检查手机地址、同一 Wi‑Fi 和电脑对应网卡地址。端口冲突可用 `--port 8873 --qr-port 8875`。 |
| 某路对时失败 | 核对原片是否拍清同一屏幕的首尾时间码。二维码残差是拟合误差，可用各路都看得清的一次接触抽查。 |
| 桌面标定待补 | 展开 02 的诊断，核对哪些帧识别到了板。若板清晰且固定，在 00 从多角度录像求内参，或添加匹配录像镜头和分辨率的档案，再在 02 选用。空间标定留出误差要求 RMS ≤ 3 px。 |
| 视触时间需要核对 | 复核时对比上一帧未接触和当前帧首次接触。任务前后均有效时，整理会在任务区间应用两端估计的延迟，保留原始触觉值与时间。 |

</details>

<details>
<summary>交接、无硬件演练与参考</summary>

接收 ZIP 的同事先解压，把含 `metadata.json` 的整个会话文件夹放到 **01 录制 → 设备、路径与会话导入 → 导入已有 Ego 会话** 显示的目录。送入工作流的片段可在 **物理交互工作流 → 01 片段输入** 并排看双目，点击触觉曲线跳帧，或添加事件标注。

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
