# macOS 部署与实机验证记录

2026-11-27（Asia/Shanghai），Apple Silicon Mac。上游提交 `e1cfc1d63c3e6d7cc471452bc0b7547cc969b379`。

**下述为 2026-11-27 的历史验收记录，当前连接状态以工作台为准。** 当时头戴双目、DECXIN EXO、新款 MatrixHand QN 织物手套完成实机录制、文件回读和工作台整理。 工作台地址：<http://127.0.0.1:8793/ego-capture/>。

| 设备 | 本机识别 | 已验证能力 |
| --- | --- | --- |
| 头戴双目 | GILABS-GTkAIMHC，USB 2207:0019 | 左右各 1920×1080；按 USB 序列号匹配；双路 HEVC 解码、原始字节流与 MCAP 保存。设备自报固件 10.1.7、hardware audio_ego_v3。 |
| EXO | DECXIN Camera，USB 1bcf:2d50 | 4000×1200，30 fps 模式；按 uniqueID 恢复设备；保存 MP4 及逐帧时间 CSV。 |
| 新手套 | AT32 Virtual Com Port，USB 2e3c:5740 | 1,500,000 波特率；本设备上报左手、460 压感槽位、五指 EMF，约 120 Hz。 |

## 最终稳定性录制

会话：`recordings/sessions/20261127-153049-3f89fc/`，时长 **12.012 秒**。

- 双目原始流读回：左右各 **343 个可解码帧**，均为 1920×1080；原始流校验失败 0。原始视频包左右为 361/360 个；录制开始后首个 HEVC 参数集/关键帧之前的帧不参与解码。
- 手套：**1,447 个有效 593 字节帧**，拒绝 0；每帧压感为 23×20；接收日志与原始文件字节数完全对应。
- EXO：MP4 回读 **358 帧**，有效帧率 **29.88 Hz**，时间戳严格递增。录制器送入编码器的计数为 359，回读计数以验证报告为准。
- 工作台实时 `recording_blocker=null`，三路预览可用；当时 MediaPipe 视觉模型已加载，现已按用户要求关闭 cam0 视觉手部推理与叠加。

机器可读结果：`runtime/hardware-validation.json`；设备状态：`runtime/station-diagnostics.json`；整理结果：`runtime/processing-validation.json`。

此前保留了一条异常短录制 `20261127-152823-1b0e77`（双目解码不足），不要把该条当作合格样本。最终通过的是上面的 12 秒稳定性录制。本次验收验证连接、文件完整性和解码；该阶段尚未完成压力标定、左右目物理确认、EXO 内参或跨设备时间同步验收。EXO 双目标定和后续世界系接入结果见 [世界系标定记录](WORLD_SPACE_CALIBRATION.md)。

## 启动与保存位置

双击根目录 `start-macos.command`，或在终端运行：

```sh
./start-macos.command
```

启动后工作台默认在 8793 监听。Ctrl+C 可停止对应终端里的服务；不要让多个工作台同时占用 USB 设备。需要另一个端口时可附加 `--port 8873`。

- 工作站配置：`capture.local.json`。
- 原始和处理后录制：`recordings/sessions/`。
- 厂商 SDK：`runtime/MatrixHandSDK-1.0.1-linux-x64/`。
- 配置、录制、SDK 和虚拟环境均被 Git 忽略，未上传 GitHub。
- EXO 来源已按设备 uniqueID 写入 `exo_sources`，重启自动恢复；设备缺失时显示错误并阻止录制，不会自动换成内置相机。

macOS 相机权限现在已授权；原先的串口沙箱限制也已解除。以后若更换启动应用，需要检查系统设置 → 隐私与安全性 → 相机中该应用的授权。

## 新手套适配范围

新增 `code/visuotactile/matrixhand_protocol.py`。根据提供的 MatrixHand SDK 1.0.1 解析逻辑，并用本机实测帧核对，实现外层长度、CRC16、订阅位图和数据块校验。本次只支持已验证的 **QN 织物组合：460 字节压感 + 97 字节 QN 块**。不宣称支持未测试的 G7 或 1088 槽位 FPC 产品。

- `glove.bin` 保存 **原始 593 字节母板帧**，不改写、不伪造成旧协议；接收时间和字节偏移保存在 `glove-reads.csv`。
- 460 压感槽位与 QN 块前 80 字节交给现有压感/五指 EMF 分析。旧触觉偏移及探针数组使用明确标注的 `legacy_qn_548_view` 内存分析布局，不能将其偏移直接用于原始母板文件。
- QN 额外 17 字节与设备 tick 块均保留在原始流；尚未把它们解释成已标定 IMU 或跨设备同步时钟。
- 新格式已接入在线预览、原始录制、离线压感序列、按时间回放和工作台整理。
- **已接入 Mac 原生骨架 SDK**：`qnbot-sdk-core/glove==2.0.0`，其内置 `dynamic_openxr_hand 0.3.9-dev.3` 为 arm64 dylib。独立桥进程通过 ExternalConnection 接收真实五指 EMF，输出厂商 OpenXR 25 点接口，保留 wrist_local、米、xyzw 语义。此路线不同于原 Linux MatrixHand SDK 1.0.1 的 21 点 RFU 封装，未声称二者数值完全相同。个人标定完成前不发布或记录推测的完整骨架。
- 新手套的触觉位点映射及静置基线尚未由操作员校准；原始计数不等于牛顿或帕斯卡。

## Mac 原生骨架与佩戴标定

本轮新增 `code/ego_capture/matrixhand_retarget_bridge.py`，通过 SDK 官方的外部输入与 Skeleton API 运行。数据始终留在本机，桥进程不打开串口；主采集进程仍保存完整原始帧。

- 原始五指位置由毫米换为米，WXYZ 换为归一化 XYZW，输入秒换为 SDK 毫秒；保留原始 QN 参考系，不预乘手背 IMU。
- 以手套 USB 序列号和真实上报手侧区分输入；SDK 状态存于 `recordings/qnbot-native/`。不会套用 Windows 旧桥的标定记录。
- SDK 接收计数、拒绝数和版本进入工作台状态的 `glove.sdk_input/sdk_version`。已验证真实数据持续接收且拒绝 0；这不等于个人骨架精度已经验证。
- 只有 SDK 报告匹配的有效标定后，才放行 `skeleton_pose` 和 `joint_command`。25 点输出接入既有显示、`openxr_skeleton.jsonl` 录制及离线读取；该阶段尚无实际佩戴标定后的骨架录制验收；后续真实 25 点与世界系验证见文末。
- 标定按钮携带本次姿势的 `request_id`，过期点击不会确认下一姿势；取消后可以重新开始。真实 SDK 启动、外部输入、第一步提示、取消和重启均已测试。

首次使用：刷新工作台，进入 **00 设备与标定 → 左手手套**。戴好手套，按页面实际提示摆姿势后，每步点击 **采集当前姿势**。当前 SDK 提供八步、每步 30 个新鲜帧：并拢、张开、MCP 弯曲、MCP/PIP 弯曲及四个对指动作。不要把 `close` 理解为握拳，以中文提示为准。全部完成后由 SDK 计算并保存标定；重新佩戴后重新标定。同一次佩戴可使用上次标定。

本轮实机状态记录：`runtime/native-sdk-validation.json`。新采集会话：`20261127-155538-36ca25`；回读报告：`runtime/native-sdk-hardware-validation.json`。12.015 秒录制回读通过：双目各 337 个可解码帧、手套 1,447 帧且拒绝 0、EXO 359 帧约 29.97 Hz。

参考：[厂商外部输入合同](https://docs.qnbot.com/zh-CN/docs/vetra-glove-pro/sdk/python/latest/data-channels)、[Skeleton API](https://docs.qnbot.com/zh-CN/docs/vetra-glove-pro/sdk/python/latest/retargeting)、[采集](https://docs.qnbot.com/zh-CN/docs/vetra-glove-pro/sdk/python/latest/capture)、[标定](https://docs.qnbot.com/zh-CN/docs/vetra-glove-pro/sdk/python/latest/calibration)。

## EXO 的 macOS 修复

AVFoundation 的临时 EAGAIN 现在会等待下一帧，不反复重开设备。DECXIN 在同一分辨率下提供 NV12/30 fps 与 YUYV/1 fps；FFmpeg 7 的格式遍历可能保留匹配的帧率、却换成后一个格式。本适配在打开后重新应用匹配的格式/帧率组合，已实测由 1 fps 恢复到约 30 fps。[FFmpeg AVFoundation 源码](https://github.com/FFmpeg/FFmpeg/blob/n7.1/libavdevice/avfoundation.m)

macOS EXO 编码使用 4 个 libx264 线程；实际保存帧率以逐帧时间戳和回读报告为准。

## 复核命令

先停止采集进程再做独占串口探测：

```sh
.venv/bin/python scripts/diagnose_station.py --serial
```

回读已有录制，无需停止服务：

```sh
.venv/bin/python scripts/verify_hardware_recording.py recordings/sessions/20261127-153049-3f89fc --output runtime/hardware-validation.json
```

自动测试：

```sh
MPLCONFIGDIR="$PWD/runtime/cache/matplotlib" .venv/bin/python -m pytest -q tests
```

最近完整回归 **62 项 Python 测试通过、6 项前端连续性测试通过**（包含世界系、EGO/IMU、ROI、解析雅可比、亮度平面与方向复用保护）。包含真实手套帧、随机分包、损坏 CRC、截断数据块、接收时间索引、旧协议兼容、相机稳定身份、EAGAIN、格式/帧率配对、失联阻止录制，以及上游标定/对时/交付测试。

本次验证使用 Python 3.11.15，依赖位于 `.venv`。重建时使用 `configs/ego-capture-macos-requirements.txt`。当前虚拟环境依赖同一任务 `work/python/` 下的 Python；移动仓库到其他电脑后重建：

```sh
UV_CACHE_DIR="$PWD/runtime/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/runtime/python" uv venv --python 3.11 .venv
UV_CACHE_DIR="$PWD/runtime/cache/uv" uv pip install --python .venv/bin/python -r configs/ego-capture-macos-requirements.txt pytest
```

MediaPipe 0.10.21 的 WHEEL 元数据声明 x86_64，`uv pip check` 因而有平台警告；实际扩展含 arm64，已验证本机导入、模型加载和实机图像推理。

## 桌面世界系与实时性更新

cam0 的视觉关节点已持久关闭（`vision_pose_enabled: false`），原始预览继续工作；用户的手套个人标定曾完成并输出 25 点，实时有效性仍以当前状态为准。

已添加世界系运动学页面 `http://127.0.0.1:8793/ego-capture/world.html?exo-stereo=1`，导入左手 1–5 标签和 34 mm 桌面板。按用户要求，世界定位现只读取固定 EXO 双目；头戴不参与手骨定位，EXO 断开也不会回退到头戴；头戴自身位姿另由 EGO 通道定位。安装初值为底面中心高约 20 mm、朝指尖约 60 mm；没有把粗量直接宣称为 SDK 安装外参。具体已知参数、测量方法和剩余工作见 [WORLD_SPACE_CALIBRATION.md](WORLD_SPACE_CALIBRATION.md)。当前真实世界骨架尚待安装对齐与实景验收。

固定 EXO 的分幅已从真实画面核对：合帧 4000×1200，前 160 列编码条，后面为两路各 1920×1200。世界页面提供双目样本采集、内参/双目外参计算及固定桌面坐标锁定。曾发现实时预览与世界定位同时转换同一 PyAV VideoFrame 导致 libswscale 崩溃；两个读取路径现共用 feed.lock，防止访问同一个缓存转换器。

本次恢复验证：已保存手套标定时以 SDK auto 模式启动，收到真实 25 节点；手动重新标定时再切换 manual。之前 manual 启动可显示 ready 但不恢复骨架输出，已通过隔离副本对比及真实数据确认并修复。状态记录见 `runtime/native-sdk-reuse-validation.json`。固定 EXO 桌面锁定与手背块定位记录见 `runtime/fixed-exo-world-validation.json`。

低延迟版本及 30 ms 目标的实测状态见 [LOW_LATENCY.md](LOW_LATENCY.md)。当前不宣称全链路达标。
