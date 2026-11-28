/* Display continuity only. Held/interpolated geometry never enters recordings. */
(function(root) {
  'use strict';
  const blend = (a, b, t) => b.map((p, i) => p.map((v, j) => a[i][j] + (v-a[i][j])*t));
  function blockVertices(T) {
    if (!T) return null;
    const out = [];
    for (const x of [0, .045]) for (const y of [-.03, .03]) for (const z of [-.03, .03])
      out.push(T.slice(0, 3).map(r => r[0]*x+r[1]*y+r[2]*z+r[3]));
    return out;
  }
  class WorldDisplay {
    constructor() { this.current = null; this.last = null; this.context = null; }
    update(state, now) {
      this.current = state;
      if (!state) return; // Network interruption: bounded hold, never indefinite.
      const context = JSON.stringify([state.config, state.table_anchor?.locked_host_ns]);
      if (context !== this.context || !state.table_anchor) {
        this.last = null;
        this.context = context;
      }
      if (!state.table_anchor || !state.available || !state.skeleton ||
          !Number.isFinite(state.frame_age_ms) || state.frame_age_ms > state.config.max_frame_age_ms) return;
      const key = `${state.camera_mono_ns}:${state.display_sample_ns || 0}`;
      if (this.last?.key === key) return; // Repeated polls cannot refresh its lifetime.
      const previous = this.sample(now);
      this.last = {
        key, receivedAt: now, ageAtReceipt: state.frame_age_ms,
        smoothing: state.display_smoothing_ms ?? 0,
        names: state.skeleton.names, points: state.skeleton.positions_world_m,
        block: blockVertices(state.T_world_from_block), mountQuality: state.mount_quality,
        maxFrameAge: state.config.max_frame_age_ms,
        fromPoints: previous?.positions_world_m || state.skeleton.positions_world_m,
        fromBlock: previous?.block_vertices || blockVertices(state.T_world_from_block)
      };
    }
    sample(now) {
      if (!this.last) return null;
      const p = this.last, elapsed = Math.max(0, now-p.receivedAt), age = p.ageAtReceipt+elapsed;
      // Includes capture/processing delay: never show a sample >= 950 ms old.
      if (age >= 950) return null;
      const t = p.smoothing > 0 ? Math.min(1, elapsed/p.smoothing) : 1;
      return {
        names: p.names, positions_world_m: blend(p.fromPoints, p.points, t),
        block_vertices: p.block && p.fromBlock ? blend(p.fromBlock, p.block, t) : p.block,
        mount_quality: p.mountQuality, age_ms: age,
        holding: !this.current?.available || age > p.maxFrameAge,
        opacity: age <= 800 ? 1 : (950-age)/150
      };
    }
  }
  class EgoDisplay {
    constructor() { this.last = null; this.context = null; this.current = null; }
    update(world, now) {
      this.current = world?.ego_head;
      if (!world) return;
      const head = world.ego_head;
      const context = JSON.stringify([world.table_anchor?.locked_host_ns, head?.calibration_id, head?.camera_generation]);
      if (!world.table_anchor || !head?.enabled || context !== this.context) {
        this.last = null;
        this.context = context;
      }
      const age=head?.pose_age_ms??head?.frame_age_ms, maxAge=head?.max_pose_age_ms??head?.max_frame_age_ms;
      if (!world.table_anchor || !head?.enabled || !(head.available||head.orientation_available) || !head.frusta_world_m ||
          !Number.isFinite(age) || age > maxAge) return;
      const key=head.pose_mono_ns??head.camera_mono_ns;
      if (key === this.last?.key) return;
      const previous = this.sample(now);
      this.last = {key, at:now, age, maxAge,imu:!!head.imu_assisted,
        orientationOnly:head.tracking_state==='imu_orientation_only',holdRemaining:head.imu_hold_remaining_ms??Infinity,
        points:head.frusta_world_m.flat(), from:previous?.frusta_world_m.flat() || head.frusta_world_m.flat()};
    }
    sample(now) {
      if (!this.last) return null;
      const p=this.last, elapsed=Math.max(0,now-p.at), age=p.age+elapsed;
      const expiry=p.imu?300:800;
      if (age>=expiry || elapsed>=p.holdRemaining) return null;
      const points=p.points; // Fresh samples draw on the next animation frame.
      return {frusta_world_m:[points.slice(0,5),points.slice(5)],
        orientation_only:p.orientationOnly,imu_assisted:p.imu,
        holding:!(this.current?.available||this.current?.orientation_available) || age>p.maxAge,
        opacity:age<=expiry-150?1:(expiry-age)/150};
    }
  }
  WorldDisplay.EgoDisplay = EgoDisplay;
  if (typeof module !== 'undefined' && module.exports) module.exports = WorldDisplay;
  else root.WorldDisplay = WorldDisplay;
})(globalThis);
