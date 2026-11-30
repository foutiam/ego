"""A held-out wrist tag pose must validate any proposed installation correction."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

from ego_capture import marker_layout, wrist_calibration, world_frame
from ego_capture.live_alignment import _matrix


def dataset():
    reference, target = marker_layout.default_layout()['markers']
    mount = _matrix(marker_layout.marker_in_wrist(target))
    mount[:3, 3] += [.012, -.008, .003]
    mount[:3, :3] = Rotation.from_euler('z', 7, degrees=True).as_matrix() @ mount[:3, :3]
    rows = []
    for i in range(4):
        wrist = np.eye(4)
        wrist[:3, :3] = Rotation.from_euler('y', i * 15, degrees=True).as_matrix()
        wrist[:3, 3] = [.03*i, 0., .6+.02*i]
        ref = wrist @ _matrix(marker_layout.marker_in_wrist(reference))
        observed = wrist @ mount
        rows.append(dict(reference=world_frame.pose(ref[:3, :3], ref[:3, 3], 'fixture'),
                         target=world_frame.pose(observed[:3, :3], observed[:3, 3], 'fixture'),
                         deviceNs=str(i+1), camera='stereo', generation=0, layout='layout',
                         ids=[reference['idx'], target['idx']]))
    return rows, reference, target, mount


def test_wrist_assist_recovers_mount_and_reports_holdout():
    rows, ref, target, true_mount = dataset()
    fit, report = wrist_calibration.fit_samples(rows, ref, target, 'layout', rows[0]['ids'])
    np.testing.assert_allclose(fit, true_mount, atol=1e-9)
    assert report['usable'] and report['before']['mm'] > 10 and report['after']['mm'] < .001
    assert report['before']['deg'] > 6 and report['after']['deg'] < .001
    # A good fit on the first three poses still fails under an inconsistent holdout.
    rows[3]['target']['translationM'][0] += .040
    same_fit, report = wrist_calibration.fit_samples(rows, ref, target, 'layout', rows[0]['ids'])
    np.testing.assert_allclose(same_fit, fit, atol=1e-9)
    assert not report['usable'] and report['after']['mm'] > 35


def test_wrist_assist_rejects_repeated_pose_and_changed_calibration():
    rows, ref, target, _ = dataset()
    with pytest.raises(ValueError):
        wrist_calibration.check_samples([rows[0], rows[0]], 'layout', rows[0]['ids'])
    with pytest.raises(ValueError):
        wrist_calibration.check_samples([rows[0], dict(rows[1], reference=rows[0]['reference'])],
                                       'layout', rows[0]['ids'])
    with pytest.raises(ValueError):
        wrist_calibration.check_samples([rows[0], dict(rows[1], generation=1)], 'layout', rows[0]['ids'])


def test_save_editor_creates_effective_profile_and_preserves_previous_recording(tmp_path):
    from types import SimpleNamespace
    from threading import RLock

    from ego_capture import wrist_profiles

    initial = marker_layout.validate_layout(marker_layout.default_layout())
    old = dict(schema=wrist_profiles.SCHEMA, profileId='station-before', label='Station wrist',
               version=1, status='validated', effectiveFrom='2020-01-01T00:00:00+00:00',
               markers=[dict(idx=row['idx'], side='left', sizeMm=row['side_m'] * 1000,
                   wrist_from_marker=dict(rotation=np.reshape(row['rotation'], (3,3)).tolist(),
                                          translationM=row['position_m'])) for row in initial['markers']])
    before = wrist_profiles.import_profile(old, tmp_path)
    invalidated = []
    app = SimpleNamespace(root=tmp_path, devices=SimpleNamespace(lock=RLock(), session=None),
                          recording_world=lambda: SimpleNamespace(wrist_profile_changed=lambda: invalidated.append(True)))
    values = wrist_calibration.handle(app, dict(action='markers', profile_id='station-before'))
    edit = values['markers'][0]
    edit['offsetMm'][0] += 8
    request = dict(action='save', profile_id='station-before', active_id='station-before',
                   sha256=values['sha256'], edits=[edit])
    saved = wrist_calibration.handle(app, request)
    assert wrist_profiles.current(tmp_path)['activeProfileId'] == saved['active']
    historic = tmp_path / 'sessions' / '20211105-130000-history'
    assert wrist_profiles.resolve(historic)['sha256'] == before['sha256']
    assert wrist_profiles.profiles(tmp_path)[saved['active']]['path'].is_file()
    assert invalidated == [True]
    with pytest.raises(ValueError, match='在用档案已变更'):
        wrist_calibration.handle(app, request)

    choices = wrist_calibration.handle(app, {'action':'setup'})
    assert choices['active'] == saved['active']
    assert {'station-before', saved['active']} <= {entry['id'] for entry in choices['profiles']}
    scope = dict(old, profileId='recording-only', recordingIds=['20211105-130000-history'])
    scoped = wrist_profiles.import_profile(scope, tmp_path)
    with pytest.raises(ValueError, match='请选择可用于工作站的档案'):
        wrist_calibration.handle(app, dict(action='activate', profile_id='recording-only', active_id=saved['active'],
                                           sha256=scoped['sha256']))
    restored = wrist_calibration.handle(app, dict(action='activate', profile_id='station-before', active_id=saved['active'],
                                                   sha256=before['sha256']))
    active = wrist_profiles.current(tmp_path)
    assert active['activeProfileId'] == restored['active']
    assert active['profile']['markers'] == old['markers']
    assert len(wrist_profiles.profiles(tmp_path)) == 4
    assert wrist_profiles.resolve(historic)['sha256'] == before['sha256']



def test_editor_checks_every_tag_on_a_matched_stereo_exposure(monkeypatch):
    from ego_capture import fiducial_registration as fiducial
    from ego_capture.hand_openxr_tracking import FisheyeCamera, project_points

    def parameters(eye):
        return dict(frame_id=f'cam{eye}', width=640, height=480, distortion_model='kannala_brandt',
                    K=[510,0,320,0,510,240,0,0,1], D=[0.,0.,0.,0.])

    intrinsics = {f'/ego/camera/{eye}/intrinsics': parameters(eye) for eye in (0, 1)}
    baseline = dict(parent_frame_id='cam0', child_frame_id='cam1',
                    translation=[.063,0,0], rotation=[0,0,0,1])
    transforms = {'/ego/camera/1/extrinsics': baseline}
    rots = [0., 0., 0.]
    def entry(idx, offset):
        return dict(idx=idx, sizeMm=40., offsetMm=[offset,0.,0.], rotationDeg=rots)

    actual = [entry(1,-35.), entry(2,35.)]
    declared = wrist_calibration.edited_rows({}, [entry(1,-35.), entry(2,25.), entry(3,90.)])
    updated = wrist_calibration.edited_rows(declared, [actual[1]])
    tags = []
    for eye in (0, 1):
        cam = FisheyeCamera.from_intrinsics(f'cam{eye}', parameters(eye))
        tags.append([dict(id=row['idx'], corners_px=project_points(
            fiducial.marker_object_points(.04) + [row['offsetMm'][0]/1000 - eye*.063,0.,.55], cam).tolist())
                     for row in actual])
    tags[0].append(dict(tags[0][0], id=10))
    image = np.full((480,640,3), 180, np.uint8)
    frame = dict(pair=[dict(rgb=image, host_ns=1000, device_ns=1000+eye) for eye in (0,1)],
                 reported=intrinsics, transforms=transforms, identity={}, tags=tags, generation=1,
                 world=None, skeletons=[])
    monkeypatch.setattr(wrist_calibration, 'frame_for_editor', lambda _: frame)
    value = wrist_calibration.editor_preview(None, 'left', declared, updated, 2)
    assert value['stereoReady'] and value['deviceNs'] == '1000'
    checks = {row['idx']: (row['status'], row['eyes']) for row in value['markers']}
    assert checks == {1:('stereo',[True,True]), 2:('stereo',[True,True]),
                      3:('no_tag',[False,False]), 10:('undeclared',[True,False])}
    pair, = value['pairs']
    assert pair['saved']['mm'] == pytest.approx(10.) and not pair['saved']['agrees']
    assert pair['edited']['mm'] < .001 and pair['edited']['agrees'] and pair['edited']['stereo']
    assert value['edited']['axes'][0] and value['saved']['axes'][0]

    # The live relationship sampler works directly from the two images' tag
    # corners, even when the currently declared relative mount is wrong.
    monkeypatch.setattr(wrist_calibration, 'frame_for_editor', lambda _, **options: frame)
    graph = wrist_calibration.editor_preview(None, 'left', declared, declared, 1,
        watch=dict(after=dict(generation=1, deviceNs='999')), graph=True)
    assert set(graph['graphMarkers']) == {1, 2}
    graph_pair, = graph['pairs']
    assert graph_pair['edited']['mm'] == pytest.approx(10.)
    assert graph_pair['edited']['stereo']
    fast_graph = wrist_calibration.editor_preview(None, 'left', declared, declared, 1,
        watch=dict(after=dict(generation=1, deviceNs='999')), graph=True, include_image=False)
    assert fast_graph['graphMarkers'] == graph['graphMarkers']
    assert 'image' not in fast_graph and 'edited' not in fast_graph

    # Editing an unseen tag still previews the moved rigid installation using
    # a visible tag. Both overlays are evaluated on the same input exposure.
    offset = dict(wrist_calibration.editor_values(updated[3]), offsetMm=[100.,0.,0.])
    moved = wrist_calibration.edited_rows(updated, wrist_calibration.reanchor_mounts(updated, offset))
    mounting = wrist_calibration.editor_preview(None, 'left', updated, moved, 3,
        watch=dict(after=None), position=True)
    assert mounting['markerId'] == 1 and mounting['status'] == 'stereo'
    assert mounting['image'] and mounting['deviceNs'] == mounting['cursor']['deviceNs']
    assert mounting['edited']['axes'][0] != mounting['saved']['axes'][0]

    mono = dict(frame, pair=(frame['pair'][0], None), tags=(tags[0], []))
    monkeypatch.setattr(wrist_calibration, 'frame_for_editor', lambda _, **options: mono)
    mounting = wrist_calibration.editor_preview(None, 'left', updated, moved, 3,
        watch=dict(after=None), position=True)
    assert mounting['markerId'] == 1 and mounting['status'] == 'monocular'
    assert mounting['image'] and mounting['deviceNs'] == mounting['cursor']['deviceNs']

    unobserved = dict(mono, tags=([], []))
    monkeypatch.setattr(wrist_calibration, 'frame_for_editor', lambda _, **options: unobserved)
    mounting = wrist_calibration.editor_preview(None, 'left', updated, moved, 3,
        watch=dict(after=None), position=True)
    assert mounting['status'] == 'no_tag' and mounting['image']
    assert 'edited' not in mounting
    monkeypatch.setattr(wrist_calibration, 'frame_for_editor', lambda _, **options: frame)
    aligned = wrist_calibration.editor_preview(None, 'left', declared, declared, 1, align_reference=1)
    assert aligned['deviceNs'] == value['deviceNs']
    assert aligned['alignment']['skippedIds'] == [3]
    correction, = aligned['alignment']['suggestions']
    assert correction['idx'] == 2
    np.testing.assert_allclose(correction['offsetMm'], actual[1]['offsetMm'], atol=.001)
    pair, = aligned['pairs']
    assert pair['beforeAlignment']['mm'] == pytest.approx(10.)
    assert pair['edited']['mm'] < .001

    watch = dict(after=None, pending={2,3})
    def poll(rows):
        return wrist_calibration.editor_preview(None, 'left', declared, rows, 1,
                                                align_reference=1, watch=watch)
    primed = poll(declared)
    assert primed == dict(alignment=dict(state='waiting_frame'), cursor=dict(generation=1, deviceNs='1000'))
    watch['after'] = primed['cursor']
    assert poll(declared) == primed
    frame['pair'][0]['device_ns'] += 10
    frame['pair'][1]['device_ns'] += 10
    tags[1] = tags[1][:1]
    waiting = poll(declared)
    assert waiting['alignment']['state'] == 'waiting_target'
    watch['after'] = waiting['cursor']
    for eye in (0,1):
        cam = FisheyeCamera.from_intrinsics(f'cam{eye}', parameters(eye))
        tags[eye] = [dict(id=row['idx'], corners_px=project_points(
            fiducial.marker_object_points(.04) + [row['offsetMm'][0]/1000 - eye*.063,0.,.55], cam).tolist())
                     for row in actual]
        frame['pair'][eye]['device_ns'] += 10
    partial = poll(declared)
    assert partial['alignment']['state'] == 'sampled'
    suggestion, = partial['alignment']['suggestions']
    assert suggestion['idx'] == 2
    watch = dict(after=partial['cursor'], pending={3})
    drafted = wrist_calibration.edited_rows(declared, [suggestion])
    for eye in (0,1):
        cam = FisheyeCamera.from_intrinsics(f'cam{eye}', parameters(eye))
        tags[eye] = [tags[eye][0],dict(id=3,corners_px=project_points(
            fiducial.marker_object_points(.04) + [.070 - eye*.063,0.,.55], cam).tolist())]
        frame['pair'][eye]['device_ns'] += 10
    completed = poll(drafted)
    last_suggestion, = completed['alignment']['suggestions']
    assert last_suggestion['idx'] == 3
    np.testing.assert_allclose(last_suggestion['offsetMm'], [70.,0.,0.], atol=.001)
    frame['generation'] = 2
    assert poll(drafted)['alignment']['state'] == 'camera_changed'

    frame['generation'] = 1
    tags[0][1] = dict(tags[0][1],id=2)
    tags[1] = tags[1][:1]
    value = wrist_calibration.editor_preview(None, 'left', declared, updated, 2)
    assert value['markers'][1]['status'] == 'monocular'
    assert not value['pairs'][0]['edited']['stereo']
    with pytest.raises(ValueError, match='至少另一枚'):
        wrist_calibration.editor_preview(None, 'left', declared, declared, 1, align_reference=1)
    tags[0].append(tags[0][1])
    value = wrist_calibration.editor_preview(None, 'left', declared, updated, 2)
    assert value['markers'][1]['status'] == 'duplicate' and not value['pairs']


def test_add_tag_to_wrist_profile_and_reopen_saved_values(tmp_path):
    from types import SimpleNamespace
    from threading import RLock
    from ego_capture import wrist_profiles

    app = SimpleNamespace(root=tmp_path, devices=SimpleNamespace(lock=RLock(), session=None),
                          recording_world=lambda: SimpleNamespace(wrist_profile_changed=lambda: None))
    first = dict(idx=7, sizeMm=50., offsetMm=[-15.,8.,25.], rotationDeg=[0.,20.,0.])
    new = dict(action='save', profile_id='@right', active_id=None, sha256=None, edits=[first])
    before = wrist_calibration.handle(app, new)
    reopened = wrist_calibration.handle(app, dict(action='markers', profile_id=before['active']))
    assert reopened['side'] == 'right'
    np.testing.assert_allclose(reopened['markers'][0]['offsetMm'], first['offsetMm'])
    second = dict(first, idx=8, sizeMm=35.)
    revision = dict(action='save', profile_id=before['active'], active_id=before['active'],
                    sha256=before['sha256'], edits=[second, dict(first, sizeMm=60.)])
    saved = wrist_calibration.handle(app, revision)
    assert saved['active'] != before['active']
    resolved = wrist_profiles.current(tmp_path)
    assert [m['sizeMm'] for m in resolved['profile']['markers']] == [60.,35.]
    assert resolved['profile']['provenance']['addedMarkerIds'] == [8]
    assert resolved['profile']['provenance']['editedMarkerIds'] == [7]
    original = wrist_profiles.profiles(tmp_path)[before['active']]
    assert len(original['profile']['markers']) == 1
    with pytest.raises(ValueError, match='编号重复'):
        wrist_calibration.edited_rows({}, [first,first])
    with pytest.raises(ValueError, match='AprilTag'):
        wrist_calibration.edited_rows({}, [dict(first,idx=wrist_calibration.TAG_ID_MAX + 1)])



def test_one_reference_corrects_position_and_rotation_for_all_stereo_tags():
    def values(idx, offset, rotation):
        return dict(idx=idx, sizeMm=35., offsetMm=offset, rotationDeg=rotation)

    physical = [
        values(1, [15., -11., 27.], [9., -21., 14.]),
        values(2, [30., 8., 31.], [40., 21., -10.]),
        values(3, [-25., 11., 12.], [-45., 6., 31.]),
        values(4, [25., 41., 32.], [-10., 2., -14.]),
    ]
    draft = [physical[0], *(values(idx, [0.,0.,0.], [0.,0.,0.]) for idx in (2,3,4,5))]
    rows = wrist_calibration.edited_rows({}, draft)
    camera_from_wrist = wrist_calibration.apply_values(values(0, [100., 65., 560.], [12., 34., -8.]))
    observations = {}
    for row in physical:
        marker = camera_from_wrist @ wrist_calibration.apply_values(row)
        observations[row['idx']] = dict(stereo=row['idx'] != 4, cameraFromMarker=world_frame.pose(
            marker[:3,:3], marker[:3,3], 'fixture'))
    alignment = wrist_calibration.align_mounts_from_exposure(observations, rows, 1)
    assert alignment['referenceId'] == 1 and alignment['skippedIds'] == [4,5]
    assert [value['idx'] for value in alignment['suggestions']] == [2,3]
    changed = wrist_calibration.edited_rows(rows, alignment['suggestions'])
    assert changed[1] == rows[1] and changed[4] == rows[4] and changed[5] == rows[5]
    for corrected, measured in zip(alignment['suggestions'], physical[1:3], strict=True):
        np.testing.assert_allclose(wrist_calibration.apply_values(corrected),
                                   wrist_calibration.apply_values(measured), atol=1e-9)
    with pytest.raises(ValueError, match='参考标签 ID 4 未通过双目'):
        wrist_calibration.align_mounts_from_exposure(observations, rows, 4)


def graph_fixture(stereo_edges):
    from ego_capture import wrist_graph
    def values(idx, offset, angles):
        return dict(idx=idx, sizeMm=35., offsetMm=offset, rotationDeg=angles)
    physical = {
        1: values(1, [15.,-11.,27.], [9.,-21.,14.]),
        2: values(2, [30.,8.,31.], [40.,21.,-10.]),
        3: values(3, [-25.,11.,12.], [-45.,6.,31.]),
        4: values(4, [25.,41.,32.], [-10.,2.,-14.]),
    }
    mounts = {idx: wrist_calibration.apply_values(value) for idx,value in physical.items()}
    rows = wrist_calibration.edited_rows({}, [physical[1], *(
        values(idx,[0.,0.,0.],[0.,0.,0.]) for idx in (2,3,4))])
    report = []
    for i, (a,b) in enumerate(stereo_edges):
        edge = dict(a=a, b=b, fit=[], holdout=[])
        for j in range(wrist_graph.FIT_MIN + wrist_graph.HOLDOUT_MIN):
            camera = wrist_calibration.apply_values(values(0,[20.+j*30.,i*34.,560.],[8.,j*13.,i*16.]))
            first, second = camera @ mounts[a], camera @ mounts[b]
            sample = dict(generation=0, deviceNs=str(100 + i*10+j),
                          aPose=world_frame.pose(first[:3,:3],first[:3,3],'fixture'),
                          bPose=world_frame.pose(second[:3,:3],second[:3,3],'fixture'))
            edge['fit' if j < wrist_graph.FIT_MIN else 'holdout'].append(sample)
        report.append(edge)
    return rows, mounts, report


def test_joint_wrist_fit_accepts_chain_and_all_pairs_with_fixed_origin():
    from itertools import combinations
    from ego_capture import wrist_graph

    for pairs in ([(1, 2), (2, 3), (3, 4)], list(combinations(range(1,5),2))):
        rows, truth, observations = graph_fixture(pairs)
        fitted, report = wrist_graph.fit(rows, 1, observations)
        assert report['state'] == 'accepted' and report['relations'] == len(pairs)
        assert report['fitExposureCount'] == len(pairs) * 3
        assert report['holdoutExposureCount'] == len(pairs) * 2
        assert len(report['pairGeometry']) == 6
        assert sum(pair['measured'] for pair in report['pairGeometry']) == len(pairs)
        for pair in report['pairGeometry']:
            expected = np.linalg.solve(truth[pair['a']], truth[pair['b']])
            np.testing.assert_allclose(pair['translationMm'], expected[:3, 3] * 1000, atol=1e-6)
        for idx in truth:
            np.testing.assert_allclose(fitted[idx], truth[idx], atol=1e-9)
        assert all(row['passed'] and row['after']['maxDeg'] < 1e-6 for row in report['pairs'])


def test_live_calibration_uses_latest_paired_exposure_even_when_world_lags():
    from threading import Lock
    from types import SimpleNamespace
    import time

    now = time.monotonic_ns()
    previous, latest = [
        tuple(dict(generation=1, host_mono_ns=now - delay, device_ns=stamp + eye) for eye in (0, 1))
        for delay, stamp in [(160_000_000, 100_000_000), (5_000_000, 200_000_000)]
    ]
    devices = SimpleNamespace(lock=Lock(), session=None, state={'mode':'live'}, serial_generation={'camera':1},
        world_camera_history=[[previous[eye], latest[eye]] for eye in (0, 1)],
        calibration={}, transforms={}, identity={}, skeleton_history=[])
    cached = dict(pair=previous, generation=1)
    app = SimpleNamespace(devices=devices, recording_world=lambda: SimpleNamespace(wrist_editor_frame=lambda: cached))
    assert wrist_calibration.frame_for_editor(app) is cached
    assert wrist_calibration.frame_for_editor(app, latest_stereo=True)['pair'] == latest
    devices.world_camera_history[1].clear()
    with pytest.raises(wrist_calibration.EditorFrameUnavailable):
        wrist_calibration.frame_for_editor(app, latest_stereo=True)


def test_manual_change_of_any_tag_moves_mounts_together():
    from ego_capture import wrist_graph

    rows, _, observations = graph_fixture([(1, 2), (2, 3), (3, 4)])
    fitted, report = wrist_graph.fit(rows, 1, observations)
    assert report['state'] == 'accepted'
    corrected = wrist_calibration.edited_rows(rows, [
        wrist_calibration.values_from_mount(idx, rows[idx]['side_m'], mount)
        for idx, mount in fitted.items()
    ])
    changed = dict(wrist_calibration.editor_values(corrected[3]), offsetMm=[13., 4., 55.],
                   rotationDeg=[72., -12., 16.])
    edits = wrist_calibration.reanchor_mounts(corrected, changed)
    assert {entry['idx'] for entry in edits} == {1, 2, 3, 4}
    moved = {entry['idx']: wrist_calibration.apply_values(entry) for entry in edits}
    np.testing.assert_allclose(moved[3], wrist_calibration.apply_values(changed), atol=1e-9)
    for a in fitted:
        for b in fitted:
            np.testing.assert_allclose(np.linalg.solve(moved[a], moved[b]),
                                       np.linalg.solve(fitted[a], fitted[b]), atol=1e-9)

    size_only = dict(wrist_calibration.editor_values(corrected[3]), sizeMm=40.)
    assert [entry['idx'] for entry in wrist_calibration.reanchor_mounts(corrected, size_only)] == [3]


def test_joint_wrist_fit_rejects_disconnected_graph_and_failed_holdout():
    from ego_capture import wrist_graph

    rows, _, disconnected = graph_fixture([(1,2), (1,3), (2,3)])
    result, report = wrist_graph.fit(rows, 1, disconnected)
    assert not result and report['connectedIds'] == [1,2,3]
    rows, _, observations = graph_fixture([(1,2), (2,3), (3,4)])
    observations[-1]['holdout'][0]['bPose']['translationM'][0] += .024
    result, report = wrist_graph.fit(rows, 1, observations)
    assert not result and report['state'] == 'rejected'
    assert report['pairs'][-1]['after']['maxMm'] > 23
    observations[-1]['holdout'][0]['deviceNs'] = observations[0]['fit'][0]['deviceNs']
    with pytest.raises(ValueError, match='不同曝光'):
        wrist_graph.fit(rows, 1, observations)
