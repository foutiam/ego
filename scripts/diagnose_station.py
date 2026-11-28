"""Bounded station diagnostics; --serial explicitly opens ports without sending commands."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))


def sdk_report(root):
    manifest = root / 'manifest.json'
    if not manifest.is_file():
        return dict(available=False, reason='未找到 MatrixHand SDK manifest.json')
    info = json.loads(manifest.read_text(encoding='utf-8-sig'))
    package = info.get('platform')
    host = (sys.platform, platform.machine().lower())
    supported = ((package == 'linux-x64' and host[0] == 'linux' and host[1] in ('x86_64', 'amd64'))
                 or (package == 'linux-arm64' and host == ('linux', 'aarch64')))
    return dict(available=supported, package_platform=package, host=list(host),
                version=info.get('version'), root=str(root),
                reason=('SDK 平台匹配；仍需完成新版协议接入验证' if supported else
                        'SDK 核心为其他平台二进制，无法在本机加载；需要 macOS arm64 核心库或完整母板协议'))


def diagnose(config_path, probe_serial=False):
    from serial.tools import list_ports
    config = json.loads(config_path.read_text(encoding='utf-8'))
    ports = list(list_ports.comports())
    result = dict(host=dict(system=sys.platform, machine=platform.machine(), python=sys.version.split()[0]),
                  config=str(config_path), serial=[], video=[], blockers=[])
    for role in ('camera', 'glove'):
        found = [p for p in ports if p.vid == config[role + '_vid'] and p.pid == config[role + '_pid']
                 and (not config.get(role + '_usb_serial') or p.serial_number == config[role + '_usb_serial'])]
        record = dict(role=role, matches=[dict(port=p.device, description=p.description,
                      vid=p.vid, pid=p.pid, serial=p.serial_number) for p in found])
        if len(found) != 1:
            result['blockers'].append(f'{role}: 需要唯一匹配的串口，当前 {len(found)} 个')
        elif probe_serial:
            import serial
            try:
                with serial.Serial(found[0].device, config.get(role + '_baudrate', 115200),
                                   timeout=.5, write_timeout=.5) as link:
                    data = link.read(4096)
                record['probe_bytes'] = len(data)
                if not data:
                    result['blockers'].append(f'{role}: 未读到数据')
            except Exception as exc:
                record['error'] = str(exc)
                result['blockers'].append(f'{role}: {exc}')
        result['serial'].append(record)
    try:
        if sys.platform == 'darwin':
            from ego_capture.video_sources import macos_sources
            result['video'] = macos_sources()
        else:
            from ego_capture.live_exo import directshow_sources
            result['video'] = directshow_sources()
    except Exception as exc:
        result['blockers'].append(f'EXO: {exc}')
    if config.get('glove_protocol') == 'matrixhand_v1':
        root = (config_path.parent / config['matrixhand_sdk_root']).resolve()
        result['matrixhand'] = sdk_report(root)
        result['matrixhand']['raw_decoder'] = 'matrixhand_v1_qn_fabric'
        from importlib.metadata import version, PackageNotFoundError
        try:
            native_version = version('qnbot-sdk-glove')
        except PackageNotFoundError:
            native_version = None
        result['matrixhand']['native_sdk_installed'] = native_version
        result['matrixhand']['skeleton_solver_available'] = native_version == '2.0.0'
        result['matrixhand']['note'] = ('原始压感与五指 EMF 使用本机解析器；骨架走独立 QN SDK 2 原生进程。'
                                     '安装状态不代表完成佩戴标定；运行/接收状态请看工作台 sdk_input。')
    result['ready'] = not result['blockers']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'capture.local.json')
    parser.add_argument('--serial', action='store_true', help='尝试打开串口并读取至多 4096 字节，不发送数据命令')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = diagnose(args.config.resolve(), args.serial)
    output = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(output, encoding='utf-8')
    print(output)
    return 0 if result['ready'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
