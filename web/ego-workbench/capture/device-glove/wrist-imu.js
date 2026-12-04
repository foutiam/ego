'use strict';

const WristImu = (() => {
  const identity = [1, 0, 0, 0];
  const oneG = 8192;
  // Bench estimate from gyro/accel response in the observed firmware.
  const radiansPerCount = 0.001;
  const flatGyroLimit = 65;
  const uprightGyroLimit = 150;
  const flatGravityCos = Math.cos(3*Math.PI/180);
  const uprightGravityCos = Math.cos(10*Math.PI/180);

  const scale = (a, k) => a.map(value => value * k);
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
  const normalize = a => scale(a, 1 / Math.hypot(...a));
  const clamp = (x, low, high) => Math.min(high, Math.max(low, x));

  function multiply([w, x, y, z], [a, b, c, d]) {
    return [w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
      w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a];
  }

  const inverse=([w,x,y,z])=>[w,-x,-y,-z];

  function rotate([w, ...axis], vector) {
    const t = scale(cross(axis, vector), 2);
    const u = cross(axis, t);
    return vector.map((value, i) => value + w * t[i] + u[i]);
  }

  function axisAngle(axis, angle) {
    return [Math.cos(angle / 2), ...scale(axis, Math.sin(angle / 2))];
  }

  function angles([w, x, y, z]) {
    const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    const pitch = Math.asin(clamp(2 * (w * y - z * x), -1, 1));
    const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    return scale([roll, pitch, yaw], 180 / Math.PI);
  }

  function usable(sample) {
    return sample && (sample.flags & 7) === 7 && [sample.gyro,sample.accel].every(v=>Array.isArray(v) && v.length===3 && v.every(Number.isFinite)) &&
      Number.isFinite(sample.timestamp);
  }

  function gravity(sample) {
    const norm = Math.hypot(...sample.accel);
    return Math.abs(norm - oneG) < 0.17 * oneG ? normalize(sample.accel) : null;
  }

  function captureGravity(sample,flat) {
    if (!usable(sample)) return null;
    const gyro=flat ? sample.gyro.map((value,i)=>value-flat.bias[i]) : sample.gyro;
    if (Math.hypot(...gyro)>=(flat ? uprightGyroLimit : flatGyroLimit)) return null;
    return gravity(sample);
  }

  // A failed HTTP read has no authority over USB connection identity.
  // Both calibration dialogs use this deadline while suppressing stale samples.
  class LiveSession {
    constructor() {
      this.key=null;
      this.lastFrame=null;
      this.lastSeen=-Infinity;
    }

    update(status,side,fresh,now=performance.now()) {
      const previous=this.key;
      const expired=previous!==null && now-this.lastSeen>=3000;
      const candidate=status?.connected && side && status.side===side
        ? JSON.stringify([status.port,status.started,side]) : null;
      if (candidate && fresh && (candidate!==previous || status.frames!==this.lastFrame)) {
        this.key=candidate;
        this.lastFrame=status.frames;
        this.lastSeen=now;
      } else if (expired || (status && candidate!==previous)) {
        this.key=null;
        this.lastFrame=null;
      }
      return expired || previous!==this.key;
    }
  }

  class Filter {
    constructor() {
      this.clear();
    }

    clear(port=null,side=null,session=null) {
      this.session=session;
      this.recentPoses=[];
      this.profileKey=port && side ? 'matrix-imu-bias-v1:'+port+':'+side : null;
      this.capture=null;
      this.flat=null;
      this.mount=null;
      this.priorState=null;
      this.fixedBias=false;
      this.offsetState='idle';
      this.orientation = identity;
      this.referenceGravity = null;
      this.zeroOrientation=identity;
      this.lastImuAt = -Infinity;
      this.timestamp = null;
      this.bias = [0, 0, 0];
      this.profileData=null;
      this.reloadProfile();
    }

    reloadProfile() {
      if (!this.profileKey) return false;
      let raw, saved;
      try {
        raw=localStorage.getItem(this.profileKey);
        if (raw===this.profileData) return false;
        saved=raw===null ? null : JSON.parse(raw);
      } catch { return false; }
      if (raw!==null) {
        const bias=saved?.bias, axes=saved?.axes;
        const unitRow=row=>Array.isArray(row) && row.length===3 && row.every(Number.isFinite) && Math.abs(Math.hypot(...row)-1)<.001;
        if (!(Array.isArray(bias) && bias.length===3 && bias.every(Number.isFinite) && Math.hypot(...bias)<flatGyroLimit &&
              Array.isArray(axes) && axes.length===3 && axes.every(unitRow) &&
              dot(cross(axes[0],axes[1]),axes[2])>.9999)) return false;
      }
      this.cancelOffset();
      this.profileData=raw;
      this.mount=saved?.axes ?? null;
      this.bias=saved?.bias ?? [0,0,0];
      this.fixedBias=!!saved;
      this.offsetState=saved ? 'saved' : 'idle';
      // Tabs can start tracking at different headings. Match the saved attitude
      // to our pose at the same device tick and retain any motion since then.
      const anchor=saved?.anchor;
      if (this.session && anchor?.session===this.session && Number.isInteger(anchor.tick) &&
          Array.isArray(anchor.relative) && anchor.relative.length===4 && anchor.relative.every(Number.isFinite) &&
          Math.abs(Math.hypot(...anchor.relative)-1)<.001) {
        let nearest=null, distance=Infinity;
        for (const pose of this.recentPoses) {
          const gap=Math.abs((pose.tick-anchor.tick)|0); // signed uint32 clock difference
          if (gap<distance) { nearest=pose; distance=gap; }
        }
        if (distance<=250) {
          const motion=multiply(inverse(nearest.orientation),this.orientation);
          this.orientation=normalize(multiply(anchor.relative,motion));
          this.zeroOrientation=identity;
          this.referenceGravity=this.mount[2];
          this.recentPoses=[];
          return true;
        }
      }
      // Legacy profiles contain installation axes only. Keep an active tab's
      // heading when applying them. A new connection acquires tilt on its first frame.
      if (this.referenceGravity && this.mount) {
        const observed=rotate(inverse(this.orientation),this.referenceGravity);
        this.alignGravity(observed,this.zeroOrientation);
      }
      return true;
    }

    canStartOffset() {
      return !!this.profileKey && !this.capture && performance.now()-this.lastImuAt<1000;
    }

    prepareOffset() {
      if (!this.profileKey || this.priorState) return;
      this.priorState=this.offsetState;
      this.offsetState='awaitFlat';
    }

    cancelOffset() {
      if (!this.priorState) return;
      this.capture=null;
      this.flat=null;
      this.offsetState=this.priorState || 'idle';
      this.priorState=null;
    }

    startOffset() {
      if (!this.priorState || this.capture) return;
      this.capture={deadline:performance.now()+6000, window:null};
      this.offsetState=this.flat ? 'samplingUp' : 'samplingFlat';
    }

    captureProgress() {
      const window=this.capture?.window;
      return window ? Math.min(1,((window.last-window.first)>>>0)/1000,window.count/12) : 0;
    }

    sampleOffset(sample) {
      const run=this.capture;
      if (!run) return;
      if (performance.now()>run.deadline) {
        this.capture=null;
        this.offsetState=this.flat ? 'retryUp' : 'retryFlat';
        return;
      }
      // Keep the user's capture request armed while they settle into pose.
      const g=captureGravity(sample,this.flat);
      if (!g) {
        run.window=null;
        return;
      }
      if (this.timestamp===sample.timestamp) return;
      let window=run.window;
      if (!window || ((sample.timestamp-window.last)>>>0)>250 ||
          dot(window.gravity,g)<(this.flat ? uprightGravityCos : flatGravityCos)) {
        window=run.window={first:sample.timestamp,gravity:g,count:0,gyro:[0,0,0],accel:[0,0,0]};
      }
      window.last=sample.timestamp;
      window.count++;
      for (let i=0;i<3;i++) {
        if (!this.flat) window.gyro[i]+=sample.gyro[i];
        window.accel[i]+=sample.accel[i];
      }
      if (this.captureProgress()<1) return;
      const up=normalize(window.accel);
      this.capture=null;
      if (!this.flat) {
        this.flat={up,bias:scale(window.gyro,1/window.count),orientation:this.orientation};
        this.offsetState='awaitUp';
        return;
      }
      // Back of the flat hand points up (+Z). In the second pose the
      // fingertips point up (+X). These two observations determine all axes.
      const z=this.flat.up, tilt=dot(z,up);
      if (Math.abs(tilt)>Math.sin(Math.PI/6)) {
        this.offsetState='retryUp';
        return;
      }
      const x=normalize(up.map((v,i)=>v-tilt*z[i]));
      this.mount=[x,cross(z,x),z];
      // Only the table-supported pose measures gyro bias.
      this.bias=this.flat.bias;
      this.fixedBias=true;
      this.alignGravity(up,this.flat.orientation);
      this.priorState=null;
      this.flat=null;
      this.timestamp=sample.timestamp;
      this.capture=null;
      this.offsetState='applied';
      try {
        const anchor=this.session ? {session:this.session,tick:sample.timestamp,
          relative:multiply(inverse(this.zeroOrientation),this.orientation)} : undefined;
        const raw=JSON.stringify({bias:this.bias,axes:this.mount,anchor});
        localStorage.setItem(this.profileKey,raw);
        this.profileData=raw;
        this.offsetState='saved';
      } catch {}
    }

    modelOrientation() {
      if (!this.mount) return this.orientation;
      // Both samples are sensor-to-session rotations. Remove the flat-pose
      // reference on the left, then express the result in anatomical axes.
      const [w,...v]=multiply(inverse(this.zeroOrientation),this.orientation);
      return [w,...this.mount.map(axis=>dot(axis,v))];
    }

    alignGravity(observed,zero=identity) {
      this.zeroOrientation=zero;
      this.referenceGravity=this.mount ? rotate(zero,this.mount[2]) : observed;
      if (!this.mount) return;
      // Correct tilt without discarding the heading accumulated since step one.
      const current=rotate(this.orientation,observed);
      const axis=cross(current,this.referenceGravity);
      const sine=Math.hypot(...axis);
      const cosine=clamp(dot(current,this.referenceGravity),-1,1);
      let correction;
      if (sine>1e-6) correction=axisAngle(scale(axis,1/sine),Math.atan2(sine,cosine));
      else if (cosine<0) correction=axisAngle(rotate(zero,this.mount[0]),Math.PI);
      if (correction) this.orientation=normalize(multiply(correction,this.orientation));
    }

    update(sample) {
      const previous=this.timestamp;
      const ready=this.integrate(sample);
      if (ready && this.session && previous!==this.timestamp) {
        this.recentPoses.push({tick:this.timestamp,orientation:this.orientation});
        if (this.recentPoses.length>128) this.recentPoses.shift();
      }
      return ready;
    }

    integrate(sample) {
      if (!sample) this.lastImuAt=-Infinity;
      this.sampleOffset(sample);
      if (!usable(sample)) return false;
      if (this.timestamp!==sample.timestamp) this.lastImuAt=performance.now();
      if (!this.referenceGravity) {
        this.timestamp=sample.timestamp;
        const up=gravity(sample);
        if (up) this.alignGravity(up);
        return !!up;
      }
      const dt = ((sample.timestamp - this.timestamp) >>> 0) / 1000;
      if (dt === 0) return !!this.referenceGravity;
      this.timestamp = sample.timestamp;
      const gravityNow = gravity(sample);
      if (dt > 0.25) return !!this.referenceGravity;

      const rawSpeed = Math.hypot(...sample.gyro);
      if (gravityNow && rawSpeed < flatGyroLimit && !this.fixedBias && !this.capture && !this.flat) {
        const blend = 1 - Math.exp(-dt / 1.2);
        this.bias = this.bias.map((value, i) => value + (sample.gyro[i] - value) * blend);
      }
      const velocity = sample.gyro.map((value, i) => (value - this.bias[i]) * radiansPerCount);
      const speed = Math.hypot(...velocity);
      if (speed > 1e-6) {
        const delta = axisAngle(scale(velocity, 1 / speed), speed * dt);
        this.orientation = normalize(multiply(this.orientation, delta));
      }

      if (gravityNow) {
        const observed = rotate(this.orientation, gravityNow);
        let axis = cross(observed, this.referenceGravity);
        let sine = Math.hypot(...axis);
        const cosine = clamp(dot(observed, this.referenceGravity), -1, 1);
        // At exactly 180° the correction can use either transverse axis.
        if (sine <= 1e-6 && cosine < 0) {
          axis = cross(observed, Math.abs(observed[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0]);
          sine = Math.hypot(...axis);
        }
        if (sine > 1e-6) {
          const error = Math.acos(cosine);
          const delta = axisAngle(scale(axis, 1 / sine), error * (1 - Math.exp(-dt / 0.45)));
          this.orientation = normalize(multiply(delta, this.orientation));
        }
      }
      return true;
    }
  }

  return {Filter, LiveSession, rotate, angles};
})();
