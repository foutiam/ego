# 远端计算

02 和 03 的默认方法可以远端运行。01 交付和 1.5 重建在本机。采集版本中 local 和 auto 都在本机运行。显式选择 remote 才会读取工作站的远端配置。

复制 configs/server-execution.json.example 为 configs/server-execution.json，填 SSH 主机、端口、用户名、操作者已有的 SSH 密钥文件名、远端执行器根目录和已登记的参考片段。首次连接时从管理员处核对主机指纹。配置和密钥留在各自设备上。

在远端执行器根目录使用 runtime/envs 下的三套解释器和单独的 models、data。02 用到的 FoundationPose、FoundationStereo、SAM 2.1 和权重按许可分别布置。代码发布包传输清单内的第一方文件。受限第三方资产由使用者按许可另行配置。

重新生成导出副本之后，核验发布号和文件哈希，再用实际输入做相对路径检查。只有配好的远端可以执行下列网络操作。

    python scripts/remote_release.py --check
    python scripts/remote_compute.py gpus
    python scripts/remote_compute.py push-code
    python scripts/remote_compute.py acceptance

计算请求使用片段标识和默认方法，上传按 SHA-256 去重。02 和 03 的远端参考计算通过后才接受批次。结果回传后通过原鲜度检查再发布，回执在数据根 logs/remote。
