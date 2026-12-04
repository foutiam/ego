"""Hardware-free API, persistence and lifecycle tests; fixtures are explicitly synthetic."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import copy
import json
import secrets
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture import guided_capture as guided
sys.path.insert(0, str(ROOT / 'scripts'))
from serve_project_reviews import Handler
from visuotactile.storage import Session, dump_json


class FixtureDevices:
    def __init__(self, root, baseline=None):
        self.root = root; self.lock = threading.RLock(); self.session = None
        self.config = dict(minimum_free_bytes=0, max_session_seconds=300, max_session_bytes=1024**3)
        self.baseline = baseline or dict(camera={}, glove={}, mode='live')
        self.state = dict(mode='live', notice='SOFTWARE FIXTURE — NOT REAL DEVICE DATA', camera={})
        self.previews = [None, None]

    def start_recording(self, metadata):
        if self.session:
            raise ValueError('Already recording')
        self.session = Session(self.root, metadata, self.config)
        self.session.metadata['evidence'] = 'synthetic_software_fixture'
        dump_json(self.session.path / 'metadata.json', self.session.metadata)
        return self.session.id

    def stop_recording(self, reason='fixture_stop'):
        if not self.session:
            return None
        session = self.session
        guided.close_manifest(session, reason)
        session.close(reason); self.session = None
        return session.id

    def snapshot(self):
        state = copy.deepcopy(self.baseline)
        state['notice'] = self.state['notice']
        state['recording'] = None if not self.session else dict(session_id=self.session.id,
            seconds=(time.monotonic_ns()-self.session.start_mono_ns)/1e9, bytes=self.session.byte_count)
        return state

    def preview_hz(self): return [0, 0]
    def drain_touch(self, cursor): return dict(samples=[], cursor=cursor, glove_stale=True)


def fixture_app(root, baseline=None):
    root.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(root=root, devices=FixtureDevices(root, baseline), token=secrets.token_hex(24),
        config=dict(port=0, station='guided-synthetic-fixture'), last_client=time.monotonic(),
        job=None, git_commit='synthetic-software-fixture',
        list_sessions=lambda: [json.loads(p.read_text('utf-8')) for p in (root/'sessions').glob('*/metadata.json')])


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'outputs')
        self.app = fixture_app(Path(self.tmp.name))

    def tearDown(self):
        self.app.devices.stop_recording(); self.tmp.cleanup()

    def begin(self, task='normal', number=1):
        return guided.begin(self.app, dict(task_id=task, number=number, scene_id='fixture'))

    def test_one_session_idempotence_and_original_raw_retention(self):
        result = self.begin(); identity = result['manifest']['session_id']
        segment = result['manifest']['active_id']
        self.app.devices.session.raw('camera', b'fixture-original-bytes', time.time_ns(), time.monotonic_ns())
        again = self.begin()
        self.assertEqual(again['manifest']['active_id'], segment)
        guided.end(self.app, dict(session_id=identity, segment_id=segment))
        second = self.begin('adjust', 2)
        self.assertEqual(second['manifest']['session_id'], identity)
        guided.finish(self.app, dict(session_id=identity))
        result = guided.change_deleted(self.app, dict(session_id=identity, segment_id=segment, deleted=True))
        self.assertTrue(result['manifest']['segments'][0]['deleted'])
        self.assertEqual((self.app.root/'sessions'/identity/'camera.bin').read_bytes(), b'fixture-original-bytes')
        result = guided.change_deleted(self.app, dict(session_id=identity, segment_id=segment, deleted=False))
        self.assertFalse(result['manifest']['segments'][0]['deleted'])
        self.assertEqual(len(result['manifest']['segments']), 2)
        self.assertEqual(result['manifest']['profile']['geometry']['height_mm'], 90)

    def test_split_boundaries_and_invalid_slots(self):
        self.assertEqual(guided.recipe()['minimum_slots'], 52)
        self.assertEqual([guided.slot('normal', i)['operation_split'] for i in (1, 6, 7, 9, 11)],
                         ['train', 'train', 'dev', 'test', 'unassigned'])
        self.assertEqual(guided.slot('sync', 10)['sync_position'], 'end')
        for task, number in [('unknown', 1), ('normal', True), ('normal', 0), ('normal', 201)]:
            with self.assertRaises(ValueError): guided.slot(task, number)

    def test_selected_cup_is_persisted_and_cannot_change_mid_session(self):
        first = guided.begin(self.app, dict(task_id='normal', number=1, object_id='white_cup_1'))
        identity = first['manifest']['session_id']
        self.assertEqual(first['manifest']['profile']['geometry']['height_mm'], 98)
        self.assertEqual(self.app.devices.session.metadata['object_id'], 'white_cup_1')
        self.assertEqual(self.app.devices.session.metadata['material'], 'unknown')
        guided.end(self.app, dict(session_id=identity, segment_id=first['manifest']['active_id']))
        with self.assertRaises(ValueError):
            guided.begin(self.app, dict(session_id=identity, task_id='normal', number=2, object_id='white_cup_2'))
        self.assertEqual(len(guided.status(self.app, identity)['manifest']['segments']), 1)
        guided.finish(self.app, dict(session_id=identity))
        self.assertEqual(guided.status(self.app, identity)['manifest']['profile']['geometry']['wall_thickness_mm'], 1)

    def test_unknown_cup_does_not_start_a_recording(self):
        with self.assertRaises(ValueError):
            guided.begin(self.app, dict(task_id='normal', number=1, object_id='unregistered_cup'))
        self.assertIsNone(self.app.devices.session)

    def test_interrupt_is_not_counted_as_completed(self):
        identity = self.begin()['manifest']['session_id']
        self.app.devices.stop_recording('device_lost')
        result = guided.status(self.app, identity)
        self.assertFalse(result['recording'])
        self.assertEqual(result['manifest']['segments'][0]['status'], 'interrupted')

    def test_reject_overlaps_and_stale_session(self):
        result = self.begin(); identity = result['manifest']['session_id']
        with self.assertRaises(ValueError): self.begin('normal', 2)
        with self.assertRaises(ValueError):
            guided.end(self.app, dict(session_id='wrong', segment_id=result['manifest']['active_id']))
        guided.finish(self.app, dict(session_id=identity))
        with self.assertRaises(ValueError):
            guided.begin(self.app, dict(session_id=identity, task_id='normal', number=2))

    def test_writer_loss_remains_interrupted_not_successful(self):
        result = self.begin(); session = self.app.devices.session
        session.close('fixture_crash'); self.app.devices.session = None
        state = guided.status(self.app, session.id)
        self.assertEqual(state['manifest']['segments'][0]['status'], 'interrupted')
        self.assertIsNone(state['manifest']['segments'][0]['end_s'])
        selected = guided.change_deleted(self.app, dict(session_id=session.id,
            segment_id=result['manifest']['active_id'], deleted=True))
        self.assertTrue(selected['manifest']['segments'][0]['deleted'])

    def station_fixture(self):
        from ego_capture.station_devices import StationDevices
        from ego_capture.live_exo import LiveExo
        device = StationDevices.__new__(StationDevices)
        device.root = self.app.root; device.config = dict(self.app.devices.config)
        device.lock = threading.RLock(); device.session = None; device.count_basis = {}
        sensor = dict(connected=True, frames=2, bytes=0, invalid_or_partial=0, last_data_mono_ns=time.monotonic_ns())
        device.state = dict(mode='live', camera=dict(sensor), glove=dict(sensor), glove_right={})
        device.serial_generation = dict(camera=0, glove=0, glove_right=0)
        device.exo = LiveExo()
        device.sequence = 0
        device.sequence_file = device.root / 'capture-sequence.json'
        device.latest = [dict(arrived=time.monotonic()), dict(arrived=time.monotonic())]
        device.identity = {}; device.channels = {}; device.calibration_record = lambda: {}
        return device

    def test_station_guided_limits_and_profile_do_not_change_normal_limits(self):
        device = self.station_fixture()
        metadata = dict(object_id='white_cup_2', scene_id='fixture', split='train')
        for capture_mode in ('normal', 'guided'):
            device.start_recording(dict(metadata, capture_mode=capture_mode))
            device.session.metadata['evidence'] = 'synthetic_software_fixture'
            self.assertEqual(device.session.metadata['object_profile']['geometry']['wall_thickness_mm'], 2)
            self.assertEqual(device.session.config['max_session_seconds'], 2400 if capture_mode == 'guided' else 300)
            self.assertEqual(device.config['max_session_seconds'], 300)
            device.stop_recording('fixture_done')

    def test_segment_named_quick_recording_and_stop_on_shared_clock(self):
        device = self.app.devices = self.station_fixture()
        identity = device.start_quick_recording('test recording', contact_calibration=True)
        session = device.session
        session.raw('camera', b'prefix', time.time_ns(), time.monotonic_ns())
        self.assertEqual(guided.status(self.app)['session_id'], identity)
        device.mark_task_boundary(identity, 'start')
        request = dict(mode='interaction', task_id='attempt', number=1, session_id=identity)
        first = guided.begin(self.app, request)['manifest']['active_id']
        request.update(number=2, previous_segment_id=first)
        second = guided.begin(self.app, request)['manifest']['active_id']
        self.assertEqual(guided.begin(self.app, request)['manifest']['active_id'], second)
        with self.assertRaises(ValueError):
            guided.begin(self.app, dict(request, number=3))
        guided.end(self.app, dict(session_id=identity, segment_id=second))
        session.raw('camera', b'gap', time.time_ns(), time.monotonic_ns())
        guided.begin(self.app, dict(mode='interaction', task_id='sync', number=1, session_id=identity))
        device.stop_recording()
        rows = guided.status(self.app, identity)['manifest']['segments']
        self.assertEqual([r['status'] for r in rows], ['recorded'] * 3)
        self.assertEqual(rows[0]['end_s'], rows[1]['start_s'])
        self.assertLess(rows[1]['end_s'], rows[2]['start_s'])
        self.assertEqual(rows[2]['end_s'], session.metadata['contact_calibration']['task_end_s'])
        self.assertEqual(session.metadata['guided_capture']['recorded_segments'], 3)
        self.assertEqual(session.metadata['name'], 'test recording')
        self.assertEqual(session.metadata['capture_mode'], 'quick')
        self.assertEqual((session.path / 'camera.bin').read_bytes(), b'prefixgap')
        with self.assertRaises(ValueError):
            guided.begin(self.app, request)
        self.assertIsNone(device.session)

    def test_http_auth_persistence_and_restart_readback(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler); server.app = self.app
        self.app.config['port'] = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        def call(path, data=None, token=None):
            request = urllib.request.Request('http://127.0.0.1:'+str(server.server_port)+'/ego-capture'+path,
                data=json.dumps(data).encode() if data is not None else None,
                headers={'Content-Type':'application/json', 'X-Capture-Token':token or self.app.token})
            with urllib.request.urlopen(request, timeout=3) as response: return json.load(response)
        try:
            with self.assertRaises(urllib.error.HTTPError) as error:
                call('/api/guided/begin', dict(task_id='normal', number=1), 'invalid')
            self.assertEqual(error.exception.code, 403)
            first = call('/api/guided/begin', dict(task_id='normal', number=1))
            identity = first['manifest']['session_id']
            call('/api/guided/end', dict(session_id=identity, segment_id=first['manifest']['active_id']))
            call('/api/guided/finish', dict(session_id=identity))
            self.assertEqual(call('/api/guided?id='+identity)['manifest']['segments'][0]['status'], 'recorded')
            self.assertEqual(call('/api/session?id='+identity)['guided_capture']['session_id'], identity)
            fresh = fixture_app(self.app.root)
            self.assertEqual(guided.status(fresh, identity)['manifest']['profile']['material'], 'foam')
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--serve', action='store_true'); parser.add_argument('--port', type=int, default=8786)
    args, rest = parser.parse_known_args()
    if not args.serve:
        unittest.main(argv=[sys.argv[0]]+rest)
    else:
        with urllib.request.urlopen('http://127.0.0.1:8793/ego-capture/api/state') as response: baseline = json.load(response)
        for key in ('token', 'origin_expected'): baseline.pop(key, None)
        app = fixture_app(_data_root.data_workspace()/'outputs/guided-capture-ui-20261020/synthetic-browser-fixture', baseline)
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler); server.app=app; app.server=server; app.config['port']=args.port
        print('SYNTHETIC_BROWSER_FIXTURE_READY', args.port, flush=True)
        try: server.serve_forever()
        finally: app.devices.stop_recording('fixture_shutdown'); server.server_close()
