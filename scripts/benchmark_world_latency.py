"""Measure real local SSE age, excluding sensor exposure and physical display scanout.

Run from the project directory: python scripts/benchmark_world_latency.py 30 runtime/report.json
The client and localhost server must share the host monotonic clock.
"""
import urllib.request,json,time,numpy as np,pathlib,collections,sys
seconds=float(sys.argv[1]) if len(sys.argv)>1 else 30
output=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else pathlib.Path('runtime/latency-validation.json')
start=time.monotonic();rows=[]
with urllib.request.urlopen('http://127.0.0.1:8793/ego-capture/api/world/stream',timeout=20) as stream:
 for line in stream:
  if not line.startswith(b'data: '):continue
  d=json.loads(line[6:]);now=time.monotonic_ns();h=d.get('ego_head',{});q=h.get('imu_status',{})
  row={k:d.get(k) for k in ['available','reason','camera_mono_ns','frame_age_ms','processing_ms','latency_ms','tag_search_modes','glove_age_ms','glove_input_age_ms','glove_sdk_delay_ms','display_sample_ns','display_pair_delta_ms','T_world_from_wrist']}
  delivery=(now-d['server_mono_ns'])/1e6
  row.update(client_mono_ns=now,delivery_ms=delivery,imu_age_ms=q.get('age_ms'),imu_ready=q.get('direction_check',{}).get('ready'),head_state=h.get('tracking_state'),head_available=h.get('available'),head_camera_ns=h.get('camera_mono_ns'),head_pose_ns=h.get('pose_mono_ns'),head_processing_ms=h.get('processing_ms'),head_age_ms=h.get('frame_age_ms'),head_pose_age_ms=h.get('pose_age_ms'),head_corners=h.get('board_corners_by_eye'))
  if d.get('camera_mono_ns'):row['wrist_receipt_to_client_ms']=(now-d['camera_mono_ns'])/1e6
  if d.get('glove_input_age_ms') is not None:row['glove_input_to_client_ms']=d['glove_input_age_ms']+delivery
  if h.get('pose_mono_ns'):row['head_orientation_receipt_to_client_ms']=(now-h['pose_mono_ns'])/1e6
  rows.append(row)
  if time.monotonic()-start>=seconds:break
valid=[r for r in rows if r['available']];unique=list({r['camera_mono_ns']:r for r in valid}.values())
def stats(v):
 if not v:return None
 out=dict(zip(['p50','p95','p99','max'],np.percentile(v,[50,95,99,100])))
 out.update(samples=len(v),under_30ms_fraction=sum(x<30 for x in v)/len(v));return out
def metric(rows,k):return stats([r[k] for r in rows if isinstance(r.get(k),(int,float))])
summary={k:metric(valid,k) for k in ['frame_age_ms','wrist_receipt_to_client_ms','glove_input_to_client_ms','glove_age_ms','glove_input_age_ms','glove_sdk_delay_ms','delivery_ms','imu_age_ms']}
summary['processing_ms']=metric(unique,'processing_ms')
head_valid=[r for r in rows if r['head_available']]
summary['head_visual_processing_ms']=metric(list({r['head_camera_ns']:r for r in head_valid}.values()),'head_processing_ms')
summary['head_orientation_receipt_to_client_ms']=metric(rows,'head_orientation_receipt_to_client_ms')
summary.update(duration_s=time.monotonic()-start,samples=len(rows),valid=len(valid),hand_frames=len(unique),head_states=dict(collections.Counter(r['head_state'] for r in rows)),head_valid=len(head_valid),imu_direction_ready=sum(bool(r['imu_ready']) for r in rows),invalid_reasons=dict(collections.Counter(r['reason'] for r in rows if not r['available'])),stages={k:stats([r['latency_ms'][k] for r in unique if r.get('latency_ms')]) for k in ['input_wait_ms','source_ms','detection_ms','geometry_ms','skeleton_ms','receipt_to_pose_ms']})
output.write_text(json.dumps({'measurement':'Live hardware SSE measured with same-host monotonic clock; excludes sensor exposure/USB before host receipt and actual screen scanout. Not motion-to-photon.', 'summary':summary,'samples':rows},ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
