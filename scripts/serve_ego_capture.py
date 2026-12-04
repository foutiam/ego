"""Start only the local capture station and its optional QR-only LAN listener."""
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread
from urllib.parse import parse_qs, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_WEB = ROOT / 'web/ego-workbench/capture-workflow'
INPUT_WIDGETS = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture.application import Application, CaptureRoutes, ROUTE
from ego_capture.incoming_recordings import IncomingRecordings


# These panels require private research assets and are hidden in the capture release.
PROJECT_ONLY_ROUTES = ('/api/policy-labels', '/api/calibration/touch-layout',
                       '/api/calibration/recordings/')


class CaptureHandler(CaptureRoutes, BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path in ('/', ROUTE):
            self.send_response(302)
            self.send_header('Location', ROUTE + '/')
            self.send_header('Content-Length', '0')
            self.end_headers()
        elif parsed.path.startswith(ROUTE + '/'):
            path = parsed.path.removeprefix(ROUTE)
            if path.startswith(PROJECT_ONLY_ROUTES):
                return self.send(404, {'error': '此功能仅在完整工作流中提供'})
            self.get_capture(path, parse_qs(parsed.query))
        elif (parsed.path in ('/workflow', '/api/workflow/tactile-series', '/api/workflow/input-details')
              or parsed.path.startswith('/workflow/')):
            self.get_input_workspace(parsed.path, parse_qs(parsed.query))
        else:
            self.send_error(404)

    def get_input_workspace(self, path, query):
        assets = {
            '/workflow': ('index.html', 'text/html'),
            '/workflow/': ('index.html', 'text/html'),
            '/workflow/workflow.css': ('workflow.css', 'text/css'),
            '/workflow/workflow.js': ('workflow.js', 'text/javascript'),
            '/workflow/input-timeline.js': ('input-timeline.js', 'text/javascript'),
            '/workflow/input-events.js': ('input-events.js', 'text/javascript'),
            '/workflow/input-recording.js': ('input-recording.js', 'text/javascript'),
            '/workflow/input-recording.css': ('input-recording.css', 'text/css'),
        }
        if path in assets:
            name, content_type = assets[path]
            asset = WORKFLOW_WEB / name
            if not asset.is_file() and name in ('input-timeline.js', 'input-events.js', 'input-recording.js', 'input-recording.css'):
                asset = INPUT_WIDGETS / name
            return self.send(200, asset.read_bytes(), content_type + '; charset=utf-8')
        registry = self.app.segments()
        try:
            if path == '/workflow/api/catalog':
                from workflow_segments import input_publication

                return self.send(200, {'clips': [dict(segment.identity(),
                    publication=input_publication(segment, registry.viewer), **{
                        field:segment.row[field] for field in ('label', 'source') if field in segment.row})
                    for segment in registry.items()]})
            if path in ('/api/workflow/tactile-series', '/api/workflow/input-details'):
                from workflow_capture_inputs import tactile_preview
                ref = {k: query.get(k, [''])[0] for k in ('clip', 'recordingId', 'segmentId', 'segmentRevision')}
                segment = registry.resolve(ref)
                if path.endswith('/input-details'):
                    from workflow_input_details import input_details
                    return self.send(200, input_details(segment, self.app))
                return self.send(200, tactile_preview(segment, query.get('view', ['legacy'])[0]))
            if path == '/workflow/api/input':
                from workflow_capture_inputs import capture_inputs
                segment = registry.resolve(query.get('clip', [''])[0])
                from ego_capture.stereo_display import load_stereo_display, segment_display_grid, stereo_frame_url
                display = load_stereo_display(segment.session)
                grid = segment_display_grid(display, segment.row['start_s'], segment.row['end_s']) if display else []
                prepared = capture_inputs(segment, project=self.app.root, full_rate=grid or None)
                by_left = {row['left_device_ns']:row for row in grid}
                frames = []
                for frame in prepared['frames']:
                    row = by_left.get(frame['leftDeviceNs'])
                    if row:
                        urls = [stereo_frame_url(display, 0, row['left_device_ns']),
                                stereo_frame_url(display, 1, row['right_device_ns'])]
                    else:
                        urls = []
                        for camera in frame['cameras']:
                            image = Path(camera)
                            encoded = urlencode({'id':segment.recording_id, 'image':(Path(image.parent.name) / image.name).as_posix()})
                            urls.append(f'{ROUTE}/api/image?{encoded}')
                    frames.append(dict(time_s=frame['time_s'],views=urls,cameraDeviceNs=frame.get('leftDeviceNs'),
                                       touch=frame['tactile'] is not None,
                                       cameraFromWorld=frame.get('cameraFromWorld'),wrists=frame.get('wrists',{}),
                                       sdkWorldPointsM=frame.get('sdkWorldPointsM',{})))
                return self.send(200, dict(ref=segment.identity(), startS=prepared['startS'], endS=prepared['endS'],
                                           frames=frames, worldFrame=prepared.get('worldFrame'),cameraAnchor=prepared['alignment']['cameraAnchor'],
                                           tactileTiming=prepared['alignment'].get('tactileClock')))
        except (ValueError, OSError, KeyError, TypeError) as error:
            return self.send(422, {'error':str(error)})
        return self.send(404, {'error':'公开版仅开放 01 片段输入'})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path.startswith(ROUTE + '/api/'):
            path = path.removeprefix(ROUTE)
            if path.startswith(PROJECT_ONLY_ROUTES):
                return self.send(404, {'error': '此功能仅在完整工作流中提供'})
            self.post_capture(path)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


class CaptureServer(ThreadingHTTPServer):
    # Match the full workbench backlog when previews and calibration requests overlap.
    request_queue_size = 256


def workstation_config(config):
    if config is not None:
        return config
    default = ROOT / 'capture.local.json'
    if not default.exists():
        template = (ROOT / 'configs/ego-capture.example.json').read_bytes()
        try:
            with default.open('xb') as stream:
                stream.write(template)
        except FileExistsError:
            pass
    return default


def main():
    if sys.platform == 'darwin':
        import cv2
        sys.setswitchinterval(.0005)
        cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='工作站配置，默认使用解压目录中的 capture.local.json')
    parser.add_argument('--port', type=int, default=8793)
    from serve_ego_qr_clock import add_phone_qr_arguments, phone_qr
    add_phone_qr_arguments(parser)
    parser.add_argument('--offline', action='store_true', help='仅处理已保存录制，不打开串口')
    args = parser.parse_args()
    with CaptureServer(('127.0.0.1', args.port), CaptureHandler) as server:
        app = Application(workstation_config(args.config), port=server.server_port, standalone=True, connect_devices=not args.offline)
        server.app = app
        inbox = IncomingRecordings(app.inbox)

        def monitor():
            while not app.devices.stop.wait(2):
                app.devices.check_recording_limits()
                app.dispatch_intake_exo()
                try:
                    inbox.dispatch(app)
                except OSError as error:
                    print(f'录制导入目录暂不可读：{error}', flush=True)

        try:
            with phone_qr(app, args):
                Thread(target=monitor, name='ego-capture-monitor', daemon=True).start()
                print(f'采集工作台：http://127.0.0.1:{server.server_port}{ROUTE}/', flush=True)
                print(f'录制目录：{app.root}', flush=True)
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.devices.close()


if __name__ == '__main__':
    main()
