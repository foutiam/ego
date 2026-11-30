const assert = require('node:assert/strict');
const test = require('node:test');
const WorldDisplay = require('../web/ego-workbench/capture/world-display.js');

function state(key=1, x=0) {
  return {available:true, camera_mono_ns:key, frame_age_ms:200,
    config:{max_frame_age_ms:500, camera:'exo1'}, table_anchor:{locked_host_ns:1},
    mount_quality:'rough_preview',
    skeleton:{names:Array.from({length:25},(_,i)=>'joint'+i), positions_world_m:Array.from({length:25},()=>[x,0,0])},
    T_world_from_block:[[1,0,0,x],[0,1,0,0],[0,0,1,0],[0,0,0,1]]};
}
test('short detection gaps keep geometry; a repeated sample cannot extend its lifetime',()=>{
  const d=new WorldDisplay(), s=state();
  d.update(s,1000);
  d.update({...s,available:false,skeleton:undefined},1200);
  assert.equal(d.sample(1200).positions_world_m.length,25);
  assert.equal(d.sample(1200).holding,true);
  assert.equal(d.sample(1200).opacity,1);
  d.update({...s,frame_age_ms:500},1300);
  assert.equal(d.sample(1600).opacity,1);
  assert.equal(d.sample(1675).opacity,.5);
  assert.equal(d.sample(1750),null);
});
test('network failure is bounded; invalidated anchor and changed source clear immediately',()=>{
  const d=new WorldDisplay(),s=state();d.update(s,1000);d.update(null,1100);
  assert(d.sample(1200));assert.equal(d.sample(1750),null);
  d.update(state(2),2000);d.update({...state(2),table_anchor:null},2010);
  assert.equal(d.sample(2010),null);
  d.update(state(3),3000);
  d.update({...state(3),available:false,config:{...s.config,camera:'exo2'}},3010);
  assert.equal(d.sample(3010),null);
});
test('new geometry is displayed immediately without modifying measured input',()=>{
  const d=new WorldDisplay();d.update(state(),0);
  const s=state(2,.1),before=JSON.stringify(s);d.update(s,200);
  assert.equal(d.sample(200).positions_world_m[0][0],.1);
  assert.equal(d.sample(245).positions_world_m[0][0],.1);
  assert.equal(d.sample(290).positions_world_m[0][0],.1);
  assert.equal(d.sample(245).block_vertices[0][0],.1);
  assert.equal(JSON.stringify(s),before);
});
test('fresh glove articulation can update within the same measured wrist frame',()=>{
  const d=new WorldDisplay();d.update({...state(1,0),display_sample_ns:10},1000);
  d.update({...state(1,.02),display_sample_ns:11,frame_age_ms:210},1010);
  assert.equal(d.sample(1010).positions_world_m[0][0],.02);
  // New glove samples cannot extend a stale camera pose's expiry.
  d.update({...state(1,.03),display_sample_ns:12,frame_age_ms:501},1301);
  assert.equal(d.sample(1750),null);
});
test('head visualization is independent of missing hand and expires after board loss',()=>{
  const d=new WorldDisplay.EgoDisplay(),w=state();
  w.available=false;delete w.skeleton;
  w.ego_head={enabled:true,available:true,frame_age_ms:100,max_frame_age_ms:500,
    camera_mono_ns:1,camera_generation:3,calibration_id:'fixture',
    frusta_world_m:[Array.from({length:5},()=>[0,0,1]),Array.from({length:5},()=>[.06,0,1])]};
  d.update(w,1000);assert.equal(d.sample(1000).frusta_world_m.length,2);
  w.ego_head.available=false;d.update(w,1200);
  assert(d.sample(1250).holding);assert.equal(d.sample(1700),null);
  w.ego_head.available=true;w.ego_head.camera_mono_ns=2;d.update(w,2000);
  w.table_anchor=null;d.update(w,2010);assert.equal(d.sample(2010),null);
});
test('fresh IMU orientation displays held position without asserting fresh visual location',()=>{
  const d=new WorldDisplay.EgoDisplay(),w=state();
  w.ego_head={enabled:true,available:false,orientation_available:true,position_valid:false,
    frame_age_ms:1200,pose_age_ms:10,max_pose_age_ms:120,imu_assisted:true,imu_hold_remaining_ms:3800,
    tracking_state:'imu_orientation_only',pose_mono_ns:30,camera_mono_ns:1,camera_generation:0,calibration_id:'test',
    frusta_world_m:[Array.from({length:5},()=>[0,0,1]),Array.from({length:5},()=>[.06,0,1])]};
  d.update(w,1000);assert(d.sample(1000).orientation_only);assert(!d.sample(1000).holding);
  assert.equal(d.sample(1290),null); // Stalled IMU is not held like a static camera.
  w.ego_head.pose_mono_ns=31;w.ego_head.imu_hold_remaining_ms=50;d.update(w,2000);
  assert.equal(d.sample(2050),null);
});

test('an Ego wrist can bridge a short missing tag without extending older geometry', () => {
  const display = new WorldDisplay.WristDisplay();
  const left = {status:'stereo_supported', wrist:{origin:[.02,0,.6]}};
  display.update('cam0', {left}, '34', 35, 1000);
  assert.equal(display.sample(1000).left.holding, false);
  display.update('cam0', {left:{status:'no_marker'}}, '35', 35, 1080);
  assert.equal(display.sample(1080).left.holding, true);
  assert.deepEqual(display.sample(1080).left.wrist, left.wrist);
  display.update('cam0', {left}, '34', 210, 1175);
  assert.equal(display.sample(1350).left, undefined);
  display.update('cam0', {left}, '36', 30, 1250);
  display.update('cam0', {left:{status:'disagree'}}, '37', 25, 1280);
  assert.equal(display.sample(1280).left, undefined);
  display.update('cam0', {left}, '38', 20, 1300);
  display.update('new camera', {}, '39', 35, 1320);
  assert.deepEqual(display.sample(1320), {});
});

test('camera overlay applies the selected eye transform and letterboxes the video', () => {
  const lens = {model:'fisheye', K:[[400,0,480],[0,405,270],[0,0,1]], D:[-.025,0,0,0], image_size:[960,540]};
  const cam0 = WorldDisplay.cameraProjector(lens, 960, 640);
  const cam1 = WorldDisplay.cameraProjector({...lens, fromCam0:[[1,0,0,-.06],[0,1,0,0],[0,0,1,0]]}, 960, 640);
  assert.deepEqual(cam0([0,0,1]), [480,320]);
  assert.deepEqual(cam1([.06,0,1]), [480,320]);
  assert.equal(cam1([0,0,-1]), null);
  const theta = Math.atan(.5);
  assert(Math.abs(cam1([.56,0,1])[0] - (480+400*theta*(1-.025*theta**2))) < 1e-8);
});
