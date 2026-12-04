"""Restart the local workbench services only once their queues are empty.

    python scripts/restart_services.py            # 8796 compute service and 8793 page/capture server
    python scripts/restart_services.py 8796       # one service
    python scripts/restart_services.py --check    # report whether a restart may happen now, change nothing

Gate (checked again right before stopping anything):
  * 8796 GET /api/queue reports idle (no job or batch queued or running), and no child python process runs under it;
  * 8793 capture is not recording (GET /ego-capture/api/live/meta has no "recording").
It polls until the gate opens (default up to 6 h) and never kills a running computation.

After the restarts it checks itself (also alone: --selfcheck): 8793 GET /healthz and 8796 GET /api/health must answer,
and every viewer script the page loads (viewer/shell.html) is fetched from 8793 at once, as a page load does; a refused
or failed fetch fails the restart.

Service rule (2026-11-30): the ONLY page front end is 8793 (scripts/serve_project_reviews.py). A port opened for testing
may serve a compute API only (submit / poll jobs), never pages. Known second page servers, kept until the owner decides:
8801 scripts/source_physics_service.py (old 04 source service, serves source-workflow-v2.html).

Registry rule (2026-11-30, lesson): the running services validate viewer/workflow-methods*.json with the code they were
started with. A new registry field or value goes live in this order: (1) extend workflow_method_registry.validate and
viewer/workflow-methods.js validate(), with tests; (2) restart with this script and pass the selfcheck; (3) only then
write the field into a registry file. Writing it first made 8796 refuse the registry (layerOrder on 03 rows,
2026-11-30: batch cancel failed until the field was removed).
"""
import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import data_root                           # noqa: E402  (2026-12-01: logs and temp under the data root)
PYTHON = str(data_root.env_python('diss'))  # service interpreter (configs/envs.json; ego-main after the switch)
LOGS = data_root.root() / 'logs'
SERVICE = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/local-service'
SERVICES = {
    '8796': dict(match='local-service\\service.py --port 8796', cwd=SERVICE,
                 args=[str(SERVICE / 'service.py'), '--port', '8796', '--exact-port'],
                 health='http://127.0.0.1:8796/api/health'),
    '8793': dict(match='serve_project_reviews.py --port 8793', cwd=ROOT,
                 args=['-B', 'scripts/serve_project_reviews.py', '--port', '8793'],
                 health='http://127.0.0.1:8793/ego-capture/api/live/meta'),
}
PAGE = 'http://127.0.0.1:8793'
SHELL = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/shell.html'
SHELL_URL = '/toporetarget-human-pilot-20261026/'


def page_scripts(shell=SHELL):
    """Every viewer script / stylesheet the workbench page references (relative src/href in shell.html)."""
    text = Path(shell).read_text(encoding='utf-8')
    refs = re.findall(r'(?:src|href)="((?:viewer/)[^"#]+\.(?:js|css)(?:\?[^"]*)?)"', text)
    return list(dict.fromkeys(refs))


def selfcheck(base=PAGE, api='http://127.0.0.1:8796/api/health', shell=SHELL, workers=64):
    """(ok, report): 8793 /healthz and 8796 /api/health answer, and all page scripts load at once from 8793."""
    problems, warnings = [], []
    try:
        get(base + '/healthz', timeout=10)
    except urllib.error.HTTPError as error:
        # An 8793 started before /healthz existed (2026-11-30) answers 404: check that the page itself loads instead
        # and warn; restarting 8793 makes /healthz available.
        if error.code != 404:
            problems.append(f'{base}/healthz: {error}')
        else:
            try:
                with urllib.request.urlopen(base + SHELL_URL + 'index.html', timeout=10) as response:
                    response.read(1)
                warnings.append('8793 是旧进程，还没有 /healthz（页面能打开）；下次空闲时重启 8793 后生效')
            except OSError as page_error:
                problems.append(f'{base}{SHELL_URL}index.html: {page_error}')
    except (OSError, ValueError) as error:
        problems.append(f'{base}/healthz: {error}')
    try:
        get(api, timeout=10)
    except (OSError, ValueError) as error:
        problems.append(f'{api}: {error}')
    refs = page_scripts(shell)

    def fetch(ref):
        try:
            with urllib.request.urlopen(base + SHELL_URL + ref, timeout=30) as response:
                response.read()
                return None
        except OSError as error:
            return f'{ref}: {error}'

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        failed = [x for x in pool.map(fetch, refs) if x]
    problems += failed
    return not problems, dict(scripts=len(refs), failed=failed, problems=problems, warnings=warnings)


def get(url, token=None, timeout=10):
    request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token} if token else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def processes():
    """[(pid, parent pid, command line)] of python processes (Windows CIM)."""
    script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
              "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "Select-Object ProcessId, ParentProcessId, CommandLine) | ConvertTo-Json -Compress")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', script], capture_output=True, text=True,
                         encoding='utf-8', errors='replace', check=True).stdout.strip()
    rows = json.loads(out) if out else []
    rows = [rows] if isinstance(rows, dict) else rows
    found = [(int(r['ProcessId']), int(r['ParentProcessId'] or 0), r.get('CommandLine') or '') for r in rows]
    if not found:
        raise RuntimeError('读不到进程列表，不能安全重启')
    return found


def find(name):
    return [row for row in processes() if SERVICES[name]['match'] in row[2]]


def gate(stuck=()):
    """(open, reasons): open only when nothing is queued, running or recording. `stuck`: batch ids to disregard,
    and only while they have no running row (a batch left hanging by an earlier failure; named explicitly)."""
    reasons = []
    token_path = data_root.data_dir(SERVICE) / 'token.txt'
    token = token_path.read_text(encoding='utf-8').strip() if token_path.is_file() else None
    try:
        queue = get('http://127.0.0.1:8796/api/queue', token)
        batches = [b for b in queue.get('batches', []) if not (b.get('id') in stuck and not b.get('running'))]
        if queue.get('jobs') or batches:
            reasons.append(f"8796 队列未清空：{len(queue.get('jobs', []))} 个任务、{len(batches)} 个批次")
    except OSError as error:
        if find('8796'):
            reasons.append(f'8796 队列状态读不到：{error}')
    rows = processes()
    for pid, _, _ in find('8796'):
        # The GPU memory probe (gpu_budget: powershell Get-Counter) and its console host are not computation.
        children = [cmd for p, parent, cmd in rows if parent == pid
                    and 'GPU Process Memory' not in (cmd or '') and 'conhost.exe' not in (cmd or '').lower()]
        if children:
            reasons.append(f'8796 还有 {len(children)} 个子进程在运行')
    try:
        meta = get(SERVICES['8793']['health'])
        if meta.get('recording'):
            reasons.append('采集正在录制')
    except OSError as error:
        if find('8793'):
            reasons.append(f'8793 录制状态读不到：{error}')
    return not reasons, reasons


def _same_python(cmd):
    """True when a service command line starts with the configured interpreter (PYTHON)."""
    head = cmd.strip().strip('"').split('"')[0].split(' -')[0].strip().lower().replace('/', chr(92))
    return head.startswith(str(PYTHON).lower().replace('/', chr(92)))


def restart(name):
    spec = SERVICES[name]
    pids = [pid for pid, _, _ in find(name)]
    # Children die with the service (e.g. 8793's glove bridge), except the companion services 8793 supervises:
    # 8796 and 8801 keep running and the new 8793 adopts them by their ports.
    children = [pid for pid, parent, cmd in processes() if parent in pids
                and 'service.py --port 8796' not in cmd and 'source_physics_service.py' not in cmd]
    for pid in children + pids:
        subprocess.run(['taskkill', '/PID', str(pid), '/F'], capture_output=True)
    if name == '8796' and find('8793'):
        # 8793 supervises 8796 (serve_project_reviews.monitor_companions) and starts a fresh one within ~5 s.
        for _ in range(45):
            time.sleep(1)
            fresh = [pid for pid, _, _ in find(name) if pid not in pids]
            if fresh and not [pid for pid, _, _ in find(name) if pid in pids]:
                try:
                    get(spec['health'], timeout=3)
                except OSError:
                    continue
                if len(find(name)) != 1:
                    raise RuntimeError(f'{name} 现在有 {len(find(name))} 个实例，请检查')
                return fresh[0]
        raise RuntimeError('8796 结束后 45 s 内 8793 没有重新拉起它，请检查数据根 logs/8796.log（旧日志在 runtime/workbench-services）')
    for _ in range(20):
        time.sleep(1)
        if not find(name):
            break
    else:
        raise RuntimeError(f'{name} 旧进程没有结束，未启动新进程')
    LOGS.mkdir(parents=True, exist_ok=True)
    out = (LOGS / f'{name}.out.log').open('ab')
    err = (LOGS / f'{name}.err.log').open('ab')
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    process = subprocess.Popen([PYTHON, *spec['args']], cwd=spec['cwd'], stdout=out, stderr=err,
                               stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True,
                               env=data_root.child_env())
    for _ in range(60):
        time.sleep(1)
        if process.poll() is not None:
            raise RuntimeError(f'{name} 新进程启动后退出（代码 {process.returncode}），见 {LOGS}')
        try:
            get(spec['health'], timeout=3)
        except OSError:
            continue
        if len(find(name)) != 1:
            raise RuntimeError(f'{name} 现在有 {len(find(name))} 个实例，请检查')
        return process.pid
    raise RuntimeError(f'{name} 重启后 60 s 内没有响应，见 {LOGS}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('services', nargs='*', help='8796 and/or 8793 (default: both)')
    parser.add_argument('--check', action='store_true', help='only report whether the gate is open')
    parser.add_argument('--selfcheck', action='store_true', help='only run the post-restart self check')
    parser.add_argument('--wait-hours', type=float, default=6.0)
    parser.add_argument('--poll-s', type=float, default=15.0)
    parser.add_argument('--stuck-batch', action='append', default=[],
                        help='batch id left hanging with no running row (e.g. after a drive loss); disregarded by the gate')
    args = parser.parse_args()
    args.services = args.services or ['8793', '8796']
    # Order (2026-12-02): 8793 supervises 8796 and relaunches it with its OWN interpreter. Restarting 8796 while an
    # 8793 on an older interpreter is alive brought 8796 back on that old interpreter. So 8793 goes first (it adopts
    # the running 8796), then 8796 (the new 8793 relaunches it on the configured interpreter). Asked for 8796 alone
    # while 8793 runs another interpreter: 8793 is restarted first as well.
    if args.services == ['8796'] and any(not _same_python(cmd) for _, _, cmd in find('8793')):
        print('8793 用的解释器和配置不一致，先重启 8793', flush=True)
        args.services = ['8793', '8796']
    args.services = sorted(set(args.services), key=['8793', '8796'].index)
    unknown = [name for name in args.services if name not in SERVICES]
    if unknown:
        parser.error(f'unknown service {unknown}; choose from {sorted(SERVICES)}')
    sys.stdout.reconfigure(encoding='utf-8')
    if args.selfcheck:
        ok, report = selfcheck()
        print('自检通过' if ok else '自检失败', json.dumps(report, ensure_ascii=False))
        return 0 if ok else 1
    deadline = time.time() + args.wait_hours * 3600
    while True:
        ok, reasons = gate(args.stuck_batch)
        if args.check:
            print('可以重启' if ok else '暂不能重启：' + '；'.join(reasons))
            return 0 if ok else 1
        if ok:
            break
        if time.time() > deadline:
            print('等待超时，未重启：' + '；'.join(reasons))
            return 1
        print(time.strftime('%X'), '等待：' + '；'.join(reasons), flush=True)
        time.sleep(args.poll_s)
    for name in args.services:
        ok, reasons = gate(args.stuck_batch)  # re-check right before each stop
        if not ok:
            print(f'{name} 未重启：' + '；'.join(reasons))
            return 1
        pid = restart(name)
        cmd = next((c for p_, _, c in find(name) if p_ == pid), '')
        note = '' if _same_python(cmd) else f'（注意：解释器不是 {PYTHON}）'
        print(name, '已重启，pid', pid, note, flush=True)
    ok, report = selfcheck()
    print('自检通过' if ok else '自检失败', json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
