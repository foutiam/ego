"""Serve existing project review outputs locally, including seekable videos."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlsplit, unquote, parse_qs
import argparse, json, os, re, socket, subprocess, sys, threading
ROOT=Path(__file__).resolve().parents[1]
PUBLIC=(ROOT/'outputs').resolve()
WORKBENCH = '/toporetarget-human-pilot-20261026/index.html'
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture.application import Application, CaptureRoutes, ROUTE

from urllib.parse import urlencode

class Handler(CaptureRoutes, SimpleHTTPRequestHandler):
 def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(PUBLIC),**kwargs)

 def redirect(self, location):
  self.send_response(302)
  self.send_header('Location', location)
  self.send_header('Content-Length', '0')
  self.end_headers()

 def do_GET(self):
  parsed = urlsplit(self.path)
  path = parsed.path
  if path == '/healthz':
   # Liveness of the single page front end (restart_services.py checks it after every restart).
   body = json.dumps(dict(ok=True, service='page', port=self.server.server_port, pid=os.getpid(),
                          requestQueueSize=getattr(self.server, 'request_queue_size', None))).encode('utf-8')
   self.send_response(200)
   self.send_header('Content-Type', 'application/json; charset=utf-8')
   self.send_header('Cache-Control', 'no-store')
   self.send_header('Content-Length', str(len(body)))
   self.end_headers()
   self.wfile.write(body)
   return
  if path == '/':
   return self.redirect(WORKBENCH + ('?' + parsed.query if parsed.query else ''))
  if path == ROUTE:
   return self.redirect(ROUTE + '/')
  if path.startswith(ROUTE + '/'):
   if path in (ROUTE + '/', ROUTE + '/index.html') and self.headers.get('Sec-Fetch-Dest') == 'document':
    return self.redirect(WORKBENCH + '?stage=input')
   return self.get_capture(path.removeprefix(ROUTE), parse_qs(parsed.query))
  if path.startswith('/frame-cache/') and '/frames/' in path:
   # 01 preview frames, cut from the segment preview videos on request (preview only).
   from workflow_frame_cache import frame_jpeg
   data = frame_jpeg(path)
   if data is None:
    return self.send_error(404)
   self.send_response(200);self.send_header('Content-Type','image/jpeg');self.send_header('Content-Length',str(len(data)))
   self.send_header('Cache-Control','public, max-age=31536000, immutable');self.end_headers();self.wfile.write(data)
   return
  if path == '/api/workflow/glove-map':
   # 03 read-only view of the 01 glove touch map a recording uses (glove_touch_maps.resolve, station_latest or pinned)
   # with every cell's faces from W (glove_surface_weights); cached per (recording, map sha256, W sha256) in hand03_glove_map.
   try:
    from hand03_glove_map import InvalidRecording, view as glove_view
    try:
     return self.send(200, glove_view(parse_qs(parsed.query).get('recording', [''])[0]))
    except InvalidRecording as error:
     return self.send(400, {'error': str(error)})
   except LookupError as error:
    return self.send(404, {'error': str(error)})
   except (OSError, ValueError, KeyError, TypeError) as error:
    return self.send(422, {'error': f'{type(error).__name__}: {error}'})
   except Exception as error:   # never leave the page without an answer
    return self.send(500, {'error': f'手套映射读取失败：{type(error).__name__}: {error}'})
  if path in ('/api/workflow/segment-results', '/api/workflow/segment-view'):
   # Node results of a registered segment for the page (registry pointers, delivery-bound); display only.
   import workflow_segment_view as segment_view
   try:
    params = parse_qs(parsed.query)
    clip = params.get('clip', [''])[0]
    if path.endswith('results'):
     return self.send(200, segment_view.results(clip))
    raw, packed = segment_view.view_payload(clip, params.get('method', [''])[0])
    gz = 'gzip' in (self.headers.get('Accept-Encoding') or '')
    body = packed if gz else raw
    self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)))
    if gz:self.send_header('Content-Encoding','gzip');self.send_header('Vary','Accept-Encoding')
    self.send_header('Cache-Control','no-store');self.end_headers()
    try:self.wfile.write(body)
    except (BrokenPipeError,ConnectionResetError):pass
    return
   except (OSError, ValueError, KeyError) as error:
    return self.send(422, {'error': str(error)})
  if path == '/api/workflow/segment-metrics':
   # 02 key numbers of a registered segment (workflow_02_seg.segment_metrics, 02-owned; read-only, null = layer absent)
   try:
    from workflow_02_seg import segment_metrics
    from workflow_segments import Segments
    clip = parse_qs(parsed.query).get('clip', [''])[0]
    return self.send(200, segment_metrics(Segments().resolve(clip).key))
   except (OSError, ValueError, KeyError, LookupError) as error:
    return self.send(422, {'error': str(error)})
  if path == '/api/workflow/method-registry':
   # Registered methods plus the testing methods discovered under viewer/workflow-methods/testing (format-checked).
   from workflow_method_registry import catalog
   try:
    return self.send(200, catalog())
   except (OSError, ValueError, KeyError) as error:
    return self.send(422, {'error': str(error)})
  if path == '/api/workflow/catalog':
   from workflow_segments import Segments
   try:
    return self.send(200, Segments().public_catalog())
   except (OSError, ValueError, KeyError) as error:
    return self.send(422, {'error': str(error)})
  if path == '/api/workflow/abc-mano-view':
   return self.send(404, {'error': '04 待接入'})
  if path in ('/api/workflow/tactile-series', '/api/workflow/input-details'):
   from workflow_segments import Segments
   from workflow_capture_inputs import tactile_preview
   try:
    params = parse_qs(parsed.query)
    reference = {key: params.get(key, [''])[0] for key in ('clip', 'recordingId', 'segmentId', 'segmentRevision')}
    segment = Segments().resolve(reference)
    if path.endswith('/input-details'):
     from workflow_input_details import input_details
     return self.send(200, input_details(segment, self.app))
    return self.send(200, tactile_preview(segment, params.get('view', ['legacy'])[0]))
   except (OSError, ValueError, KeyError) as error:
    return self.send(422, {'error': str(error)})
  if path == '/api/workflow/input-preview':
   from workflow_segments import Segments
   from workflow_capture_inputs import capture_inputs
   try:
    params = parse_qs(parsed.query)
    ref = {key: params.get(key, [''])[0] for key in ('recordingId', 'segmentId', 'segmentRevision')}
    registry = Segments()
    segment = registry.resolve(ref)
    if segment.legacy:
     raise ValueError('Historical previews use their existing recorded catalog assets')
    from workflow_frame_cache import load_index, cache_dir, delivery_manifest, shared_recording_payload
    if segment.row.get('recording_format') != 'touchscale_rgbd' and load_index(segment):
     return self.send(200, json.loads((cache_dir(segment) / 'overlay.json').read_text(encoding='utf8')))
    data = capture_inputs(segment)
    from workflow_recorded_perception import preview_results
    if data.get('recordingFormat') == 'touchscale_rgbd':
     from workflow_touchscale import TRACK, HAND
     methods = {TRACK:dict(available=False), HAND:dict(available=False)}
     frames = [dict(time_s=row['time_s'],cameras=[dict(rawUrl='/'+p.removeprefix('outputs/'),
             deviceNs=row['deviceNs'],stream=stream) for p,stream in zip(row['cameras'],('rgb_head','wrist_left','wrist_right'),strict=True)],
             recordedPerception={},overlays={},tactile=row['tactile'],sourceStreams=row['streams']) for row in data['frames']]
     for method, results in preview_results(segment, registry.registry, data):
      methods[method] = dict(available=True)
      for frame, result in zip(frames,results,strict=True):
       frame['recordedPerception'][method] = result
     return self.send(200,dict(clip=segment.key,segmentIdentity=segment.identity(),frameCount=len(frames),
         frames=frames,methods=methods,recordingFormat=data['recordingFormat'],
         recordingMetadata=data['recordingMetadata'],alignment=data['alignment'],
         associationClock=data['associationClock'],physicalExposureSyncQualified=False))
    # Aligned segments are served from the 01 segment display cache (decoded once, precomputed overlay).
    # Without a cache the QC previews are returned and flagged; nothing is decoded on request.
    from workflow_alignment import alignment_state
    from workflow_frame_cache import capture_payload
    aligned = alignment_state(segment)['aligned']
    payload = shared_recording_payload(segment, registry.registry, data=data,
                                       delivery=delivery_manifest(segment))
    if payload is None:
     payload = capture_payload(segment, registry.registry, data=data)
     if aligned:
      payload['frameCache'] = 'missing'
    return self.send(200, payload)
   except (OSError, ValueError, KeyError) as error:
    return self.send(422, {'error': str(error)})
  if path != '/api/recordings':
   return super().do_GET()
  from ego_recordings import scan
  try:
   body = json.dumps(scan(publish=False), ensure_ascii=False).encode('utf-8')
  except OSError:
   self.send_error(503, 'Recording folders unavailable')
   return
  self.send_response(200)
  self.send_header('Content-Type', 'application/json; charset=utf-8')
  self.send_header('Content-Length', str(len(body)))
  self.send_header('Cache-Control', 'no-store')
  self.end_headers()
  self.wfile.write(body)

 def do_POST(self):
  path = urlsplit(self.path).path
  if path == ROUTE + '/qr-touch':
   # 2026-12-01: iPad tap sync from the QR page opened on this computer (the LAN listener has its own do_POST)
   from ego_capture.qr_display import record_taps
   try:
    length = int(self.headers.get('Content-Length') or 0)
    if not 0 < length <= 16384:
     raise ValueError('body size')
    return self.send(200, record_taps(self.rfile.read(length)))
   except (ValueError, TypeError) as error:
    return self.send(400, {'error': str(error)})
  if path.startswith(ROUTE + '/api/'):
   return self.post_capture(path.removeprefix(ROUTE))
  self.send_error(404)

 def list_directory(self,path):self.send_error(403,'Directory listings disabled');return None
 def translate_path(self,path):
  u=unquote(urlsplit(path).path)
  if u.startswith('/data/exports/'):   # downloadable packages under the data root (follows capture_config output_root)
   import data_root
   base=data_root.layer('exports').resolve();p=(base/u.removeprefix('/data/exports/')).resolve()
   return str(p) if _data_root.within(p, base) and p!=base and p.suffix.lower()=='.zip' and p.is_file() else str(PUBLIC/'__denied__')
  rel_url=unquote(urlsplit(path).path).lstrip('/')
  if 'local-service' in Path(rel_url).parts:
   return str(PUBLIC/'__denied__')
  if rel_url.endswith('/viewer/source30-api-config.js'):
   generated = _data_root.viewer_data() / 'source30-api-config.js'
   if generated.is_file():
    return str(generated)
  p=(PUBLIC/rel_url).resolve()
  if _data_root.within(p, PUBLIC) and p.exists():return str(p)
  # mirror layout (2026-12-02): data under the data workspace keeps the old relative tree, so the same URL is
  # looked up there after the code folder (page URLs do not change when the data moves)
  import data_root
  data_public=(data_root.data_workspace()/'outputs').resolve();q=(data_public/rel_url).resolve()
  if _data_root.within(q, data_public) and q.exists():return str(q)
  return str(p) if _data_root.within(p, PUBLIC) else str(PUBLIC/'__denied__')
 def send_head(self):
  p=Path(self.translate_path(self.path))
  if not p.is_file():self.send_error(404);return None
  st=p.stat();header=self.headers.get('Range')
  # 2026-12-01 (load time): validators + 304, and gzip for text files (whole-file GETs only; a Range answer is never
  # compressed, so byte offsets stay those of the file -- 03 Range-reads one member of an .npz)
  etag='"%x-%x"'%(st.st_mtime_ns,st.st_size)
  immutable=urlsplit(self.path).path.startswith('/frame-cache/')
  cache='public, max-age=31536000, immutable' if immutable else 'no-cache'
  if not header and (self.headers.get('If-None-Match')==etag or (not self.headers.get('If-None-Match') and _not_modified(self.headers.get('If-Modified-Since'),st.st_mtime))):
   self.send_response(304);self.send_header('ETag',etag);self.send_header('Cache-Control',cache);self.send_header('Content-Length','0');self.end_headers();return None
  if not header and st.st_size>2048 and 'gzip' in (self.headers.get('Accept-Encoding') or '') and p.suffix.lower() in GZIP_SUFFIXES:
   data=_gzipped(p,st)
   self.send_response(200);self.send_header('Content-Type',self.guess_type(str(p)));self.send_header('Content-Encoding','gzip');self.send_header('Vary','Accept-Encoding')
   self.send_header('Content-Length',str(len(data)));self.send_header('ETag',etag);self.send_header('Last-Modified',self.date_time_string(st.st_mtime));self.send_header('Cache-Control',cache)
   self.end_headers();self._range_remaining=len(data);import io;return io.BytesIO(data)
  f=p.open('rb');size=st.st_size;start,end=0,size-1;partial=False
  if header:
   m=re.fullmatch(r'bytes=(\d*)-(\d*)',header.strip())
   if not m:f.close();self.send_error(416);return None
   if m.group(1):start=int(m.group(1));end=min(int(m.group(2)) if m.group(2) else end,end)
   elif m.group(2):start=max(0,size-int(m.group(2)))
   else:f.close();self.send_error(416);return None
   if start> end or start>=size:f.close();self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return None
   partial=True
  # 01 segment display cache files are immutable (URLs carry ?v=<sha>); everything else revalidates.
  self.send_response(206 if partial else 200);self.send_header('Content-Type',self.guess_type(str(p)));self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1));self.send_header('Last-Modified',self.date_time_string(st.st_mtime));self.send_header('ETag',etag);self.send_header('Cache-Control',cache)
  if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
  self.end_headers();f.seek(start);self._range_remaining=end-start+1;return f
 def copyfile(self,source,outputfile):
  remaining=self._range_remaining
  while remaining:
   block=source.read(min(1024*1024,remaining))
   if not block:break
   outputfile.write(block);remaining-=len(block)
 def log_message(self,format,*args):pass
GZIP_SUFFIXES = {'.json', '.js', '.css', '.html', '.txt', '.csv', '.svg', '.jsonl'}
_GZIP_CACHE = {}          # (path, mtime_ns, size) -> gzip bytes; bounded by _GZIP_BUDGET
_GZIP_BUDGET = 256 * 1024 * 1024
_GZIP_LOCK = threading.Lock()


def _gzipped(path, st):
    import gzip
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _GZIP_LOCK:
        hit = _GZIP_CACHE.get(key)
    if hit is not None:
        return hit
    data = gzip.compress(path.read_bytes(), compresslevel=5, mtime=0)
    with _GZIP_LOCK:
        for old in [k for k in _GZIP_CACHE if k[0] == key[0]]:
            del _GZIP_CACHE[old]
        while _GZIP_CACHE and sum(map(len, _GZIP_CACHE.values())) + len(data) > _GZIP_BUDGET:
            del _GZIP_CACHE[next(iter(_GZIP_CACHE))]
        _GZIP_CACHE[key] = data
    return data


def _not_modified(header, mtime):
    if not header:
        return False
    from email.utils import parsedate_to_datetime
    try:
        return int(mtime) <= parsedate_to_datetime(header).timestamp()
    except (TypeError, ValueError, IndexError):
        return False


def monitor_companions(stop):
    """Keep the calculation and source result endpoints available for the workbench."""
    viewer = PUBLIC / 'toporetarget-human-pilot-20261026' / 'viewer'
    commands = {
        8796: (viewer / 'local-service' / 'service.py', '--port', '8796', '--exact-port'),
        # 8801 (scripts/source_physics_service.py, old 04 source service with its own page source-workflow-v2.html) is no
        # longer started (2026-11-30): 8793 is the only page front end and the 04 page runs on 8793 / 8796.
    }
    import data_root                       # temp, pure caches and logs under the data root (2026-12-01)
    log_dir = data_root.layer('logs')
    env = dict(data_root.child_env(), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    children = {}
    while not stop.is_set():
        for port, command in commands.items():
            child = children.get(port)
            if child is not None and child.poll() is None:
                continue
            with socket.socket() as probe:
                probe.settimeout(0.3)
                if probe.connect_ex(('127.0.0.1', port)) == 0:
                    continue
            try:
                with (log_dir / f'{port}.log').open('ab') as log:
                    children[port] = subprocess.Popen(
                        [sys.executable, *map(str, command)], cwd=ROOT, env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                    )
            except OSError as error:
                print(f'Workbench service {port} could not start: {error}', file=sys.stderr, flush=True)
        stop.wait(5)


class WorkbenchServer(ThreadingHTTPServer):
    """8793 page / capture server. The workbench page requests ~60 static files at once over HTTP/1.0 (one connection
    each); with socketserver's default listen backlog of 5, Windows refused part of such a burst (ERR_CONNECTION_REFUSED,
    review-model.js missing -> the page stayed on 'loading'; reproduced 8 of 100 concurrent requests refused,
    2026-11-30). A deep backlog lets the accept loop catch up instead."""
    request_queue_size = 256
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8793)
    from serve_ego_qr_clock import add_phone_qr_arguments, phone_qr
    add_phone_qr_arguments(parser)
    args = parser.parse_args()
    import data_root
    capture_config = ROOT / 'code/ego_capture/capture_config.json'
    service_config = PUBLIC / 'toporetarget-human-pilot-20261026/viewer/local-service/service-config.json'
    for config, template in [(capture_config, 'capture_config'), (service_config, 'service-config')]:
        if not config.is_file():
            parser.error(f"复制 capture/configs/{template}.json.example 到 {config.relative_to(ROOT).as_posix()}")
    data_root.apply()
    from workflow_method_registry import enable_persistence
    enable_persistence()                       # this process (8793 + capture) also uses <data root>/tmp, /cache
    with WorkbenchServer(('127.0.0.1', args.port), Handler) as server:
        app = Application(port=server.server_port)
        server.app = app
        from ego_capture.incoming_recordings import IncomingRecordings
        incoming = IncomingRecordings(app.inbox)
        incoming.inbox.mkdir(parents=True, exist_ok=True)

        def monitor_recording():
            while not app.devices.stop.wait(5):
                app.devices.check_recording_limits()
                app.dispatch_intake_exo()
                try:
                    incoming.dispatch(app)
                except OSError as error:
                    print(f'Could not scan capture import directory: {error}', file=sys.stderr, flush=True)

        threading.Thread(target=monitor_recording, name='ego-recording-monitor', daemon=True).start()
        if server.server_port == 8793:
            threading.Thread(target=monitor_companions, args=(app.devices.stop,),
                             name='ego-workbench-services', daemon=True).start()
        print(json.dumps(dict(pid=os.getpid(), workbench=f'http://127.0.0.1:{server.server_port}/',
                              project=str(ROOT), captures=str(app.root))), flush=True)
        try:
            with phone_qr(app, args):
                server.serve_forever()
        finally:
            app.devices.close()


if __name__ == '__main__':
    main()
