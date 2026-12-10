// Arcade kart physics + chase camera. UMD: require() in Node, global KARTPHYS in the browser. No DOM. Deterministic, fixed 1/60 s tick.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(); else root.KARTPHYS = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const DEG = Math.PI / 180;
  const defaults = {
    dt: 1 / 60,
    vmax: 75, accel: 40, drag: 0.35, roll: 2.0, brake: 60, reverseMax: 12, overDrag: 2.0,          // m/s, m/s^2 (clip scale: cruising 60-75 m/s)
    steerTau: 0.10, maxYawRate: 2.2, minTurnRadius: 22,                                           // yaw rate (rad/s) = steer * min(maxYawRate, speed/minTurnRadius)
    skidYawMul: 1.45, skidMinTime: 0.8, skidMinSpeed: 15, boostTime: 1.0, boostVmaxMul: 1.2, boostAccel: 30, driftAngle: 0.28, driftTau: 0.15,
    nitroVmaxMul: 1.33, nitroAccel: 40, nitroDrain: 1 / 6, nitroSmall: 0.2, nitroBig: 1.0,
    offroadVmaxMul: 0.55, offroadMargin: 1.0, offroadCls: 1,
    pickupRadius: 1.6, bananaTime: 1.0, bananaSpeedMul: 0.3,
    kartRadius: 0.65, hitSpeedMul: 0.5, collide: 1,
    suspTau: 0.08, wheelBase: 1.0, track: 1.1, wheelR: 0.22,
    camDist: 5.6, camHeight: 1.5, camLookUp: 0.6, camYawTau: 0.25, camPosTau: 0.10, camYTau: 0.12,
    driftTauOff: 0.30, camDriftK: 1.0,
    camRigid: 1.0,
    camRollK: -1.0, camRollTau: 0.15,   // camera roll follows the kart's roll on banked road (sign: camera roll + = right side up)
    camDistMin: 2.6, keySteer: 0.34,   // play mode: keyboard steering magnitude (analog logs use the full range)
    sparkOn: 9, sparkOff: 6,   // skid sparks fly while the drift angle exceeds this (deg); clip: sparks coincide with camera swing
    camPitchFixed: null,   // if set: camera pitch at zero slope (deg), independent of distance
    zipperTime: 1.6, zipperVmaxMul: 1.3, zipperAccel: 60, bananaRadius: 1.0, gaugeMul: 1.075,
    slipTau: 0, camSlopeK: 0.9, camPitchTau: 0.12, camDistV: 0.076, camDistTau: 0.25,   // slip: travel direction lags body yaw; camera pitch follows slope; camera distance grows with speed
    camFov: 80, camFovBoost: 6, camFovTau: 0.4, camMinAbove: 0.3, camPitchOff: 0,
  };
  function angDiff(a, b) { let d = (a - b) % 360; if (d > 180) d -= 360; if (d < -180) d += 360; return d; }

  function create(scene, phys) {
    const P = Object.assign({}, defaults, phys || {});
    scene = scene || {};
    const T = scene.terrain || null;
    function height(x, z) {
      if (!T || !T.h) return 0;
      let fx = (x - T.x0) / T.cell, fz = (z - T.z0) / T.cell;
      fx = Math.max(0, Math.min(T.nx - 1.001, fx)); fz = Math.max(0, Math.min(T.nz - 1.001, fz));
      const ix = Math.floor(fx), iz = Math.floor(fz), tx = fx - ix, tz = fz - iz, i = iz * T.nx + ix;
      const h = T.h;
      return (h[i] * (1 - tx) + h[i + 1] * tx) * (1 - tz) + (h[i + T.nx] * (1 - tx) + h[i + T.nx + 1] * tx) * tz;
    }
    function cls(x, z) {
      if (!T || !T.cls) return -1;
      const ix = Math.round((x - T.x0) / T.cell), iz = Math.round((z - T.z0) / T.cell);
      if (ix < 0 || iz < 0 || ix >= T.nx || iz >= T.nz) return 0;
      return T.cls[iz * T.nx + ix];
    }
    // road polyline
    const R = (scene.road && scene.road.pts) || [];
    const NR = R.length;
    function roadNearest(x, z, hint) {
      if (NR < 2) return { i: 0, d: 0, hw: 1e9, t: 0 };
      let best = 1e18, bi = 0, bt = 0;
      const scan = (a, b) => {
        for (let i = a; i < b; i++) {
          const p = R[i], q = R[i + 1], dx = q[0] - p[0], dz = q[2] - p[2], L2 = dx * dx + dz * dz || 1e-9;
          let t = ((x - p[0]) * dx + (z - p[2]) * dz) / L2; t = t < 0 ? 0 : t > 1 ? 1 : t;
          const ex = p[0] + dx * t - x, ez = p[2] + dz * t - z, d2 = ex * ex + ez * ez;
          if (d2 < best) { best = d2; bi = i; bt = t; }
        }
      };
      if (hint >= 0) { scan(Math.max(0, hint - 6), Math.min(NR - 1, hint + 12)); if (best > 400) { best = 1e18; scan(0, NR - 1); } }
      else scan(0, NR - 1);
      const p = R[bi], q = R[bi + 1], hw = (p[3] || 4) * (1 - bt) + (q[3] || 4) * bt;
      return { i: bi, t: bt, d: Math.sqrt(best), hw };
    }
    // colliders in a hash grid
    const CELL = 8, grid = new Map(), cols = [];
    function addCol(c) {
      const r = c.R; const x0 = Math.floor((c.x - r) / CELL), x1 = Math.floor((c.x + r) / CELL), z0 = Math.floor((c.z - r) / CELL), z1 = Math.floor((c.z + r) / CELL);
      const id = cols.length; cols.push(c);
      for (let gz = z0; gz <= z1; gz++) for (let gx = x0; gx <= x1; gx++) { const k = gx * 73856093 ^ gz * 19349663; let a = grid.get(k); if (!a) grid.set(k, a = []); a.push(id); }
    }
    function addSeg(a, b, rad) {   // capsule as a chain of circles
      const dx = b[0] - a[0], dz = b[2] - a[2], L = Math.hypot(dx, dz), n = Math.max(1, Math.ceil(L / (rad * 1.5 + 0.2)));
      for (let i = 0; i <= n; i++) addCol({ k: 0, x: a[0] + dx * i / n, z: a[2] + dz * i / n, r: rad, R: rad });
    }
    if (P.collide) for (const o of (scene.objects || [])) {
      if (!o || !o.t || o.nocol) continue;
      const p = o.p || [0, 0, 0];
      if (o.t === 'conifer') { const r = 0.18 + 0.02 * (o.h || 10); addCol({ k: 0, x: p[0], z: p[2], r, R: r }); }
      else if (o.t === 'tree') { const r = 0.25 + 0.025 * (o.h || 8); addCol({ k: 0, x: p[0], z: p[2], r, R: r }); }
      else if (o.t === 'rock') { const s = o.s || [1, 1, 1]; const r = 0.5 * Math.max(s[0], s[2]) * 0.85; addCol({ k: 0, x: p[0], z: p[2], r, R: r }); }
      else if (o.t === 'cow') addCol({ k: 0, x: p[0], z: p[2], r: 0.8, R: 0.8 });
      else if (o.t === 'box' || o.t === 'house') {
        const s = o.s || [1, 1, 1];
        if (o.t === 'box') { const yb = p[1] - s[1] / 2; if (yb > height(p[0], p[2]) + 1.0 || o.nocol) continue; }
        const w = s[0] / 2, d = s[2] / 2, a = (o.rot || 0) * DEG;
        addCol({ k: 1, x: p[0], z: p[2], w, d, c: Math.cos(a), s: Math.sin(a), R: Math.hypot(w, d) });
      } else if (o.t === 'fence' && o.a && o.b) addSeg(o.a, o.b, o.style === 'parapet' ? 0.3 : 0.15);
    }
    const items = (scene.items || []).map(it => ({ t: it.t, x: it.p[0], y: it.p[1], z: it.p[2], amt: it.amt }));
    const S = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, speed: 0, steer: 0, nitro: 0, skid: 0, skidTime: 0, boost: 0, spin: 0, drift: 0, onRoad: true, clock: 0, frame: 0,
      nitroOn: false, hitting: false, wheelRot: 0, vyaw: 0, ri: -1, progress: 0, fovK: 0,
      cyaw: 0, cx: 0, cy: 0, cz: 0, vdir: 0, cpitch: 0, croll: 0, cspeed: 0, skidAmt: 0, sparks: 0, item: null, zip: 0, speedFrac: 0, taken: 0, events: [] };
    const takenArr = new Uint8Array(items.length);
    function ev(type, extra) { S.events.push(Object.assign({ f: S.frame, type, x: +S.x.toFixed(3), z: +S.z.toFixed(3) }, extra || {})); }
    function reset(st) {
      st = Object.assign({}, scene.start || {}, st || {});
      S.x = st.x || 0; S.z = st.z || 0; S.yaw = st.yaw || 0; S.speed = st.speed || 0; S.nitro = st.nitro || 0; S.clock0 = st.clock || 0; S.clock = S.clock0;
      S.y = height(S.x, S.z); S.pitch = 0; S.roll = 0; S.steer = st.steer || 0; S.skid = 0; S.skidTime = 0; S.boost = 0; S.spin = 0; S.drift = st.drift || 0; S.skidAmt = 0; S.frame = 0;
      S.nitroOn = false; S.hitting = false; S.wheelRot = 0; S.vyaw = 0; S.fovK = 0; S.events = []; takenArr.fill(0);
      const rn = roadNearest(S.x, S.z, -1); S.ri = rn.i; S.progress = rn.i + rn.t; S.onRoad = true;
      slope(1);
      S.cyaw = st.camYaw != null ? st.camYaw : S.yaw; S.cx = st.cx != null ? st.cx : S.x; S.cy = S.y; S.cz = st.cz != null ? st.cz : S.z;
      S.item = st.item || null; S.zip = 0; S.speedFrac = 0; S.sparks = 0;
      S.vdir = st.vdir != null ? st.vdir : S.yaw; S.cpitch = S.pitch; S.croll = S.roll; S.cspeed = st.cspeed != null ? st.cspeed : S.speed;
    }
    function slope(k) {
      const yw = S.yaw * DEG, sx = Math.sin(yw), cz = Math.cos(yw), hb = P.wheelBase / 2, ht = P.track / 2;
      const hf = height(S.x + sx * hb, S.z + cz * hb), hr = height(S.x - sx * hb, S.z - cz * hb);
      const hl = height(S.x + cz * ht, S.z - sx * ht), hrt = height(S.x - cz * ht, S.z + sx * ht);   // local +x (left) = (cos,0,-sin)
      const tp = Math.atan2(hf - hr, P.wheelBase) / DEG, tr = Math.atan2(hl - hrt, P.track) / DEG;
      S.pitch += (tp - S.pitch) * k; S.roll += (tr - S.roll) * k;
    }
    function step(inp) {
      inp = inp || {}; const dt = P.dt; S.frame++; S.clock = S.clock0 + S.frame * dt;
      let steer = +inp.steer || 0; steer = steer < -1 ? -1 : steer > 1 ? 1 : steer;
      let acc = inp.accel == null ? 0 : +inp.accel; acc = acc < 0 ? 0 : acc > 1 ? 1 : acc;
      const brake = !!inp.brake, wantNitro = !!inp.nitro;
      let skA = +inp.skid || 0; skA = skA < 0 ? 0 : skA > 1 ? 1 : skA;   // skid/drift input is analog 0..1 (keyboard = 1)
      const wantSkid = skA > (S.skid ? 0.04 : 0.12);
      if (inp.use && S.item) { if (S.item === 'zipper') { S.zip = P.zipperTime; ev('zipper'); } S.item = null; }
      if (S.zip > 0) S.zip -= dt;
      if (S.spin > 0) { S.spin -= dt; acc = 0; }
      S.steer += (steer - S.steer) * (1 - Math.exp(-dt / P.steerTau));
      // on/off road
      const rn = roadNearest(S.x, S.z, S.ri); S.ri = rn.i; S.progress = rn.i + rn.t;
      const c = cls(S.x, S.z);
      const on = NR < 2 ? true : !(rn.d > rn.hw + P.offroadMargin || (P.offroadCls && c === 0 && rn.d > rn.hw * 0.6));
      if (on !== S.onRoad) { S.onRoad = on; ev(on ? 'onroad' : 'offroad'); }
      // nitro
      const nit = wantNitro && S.nitro > 0 && S.spin <= 0;
      if (nit !== S.nitroOn) { S.nitroOn = nit; ev(nit ? 'nitro_on' : 'nitro_off'); }
      if (nit) S.nitro = Math.max(0, S.nitro - P.nitroDrain * dt);
      // skid
      const sk = wantSkid && (S.skid || Math.abs(S.steer) > 0.05) && S.speed > P.skidMinSpeed && S.spin <= 0;
      S.skidAmt = sk ? skA : 0;
      if (sk && !S.skid) { S.skid = 1; S.skidTime = 0; S.skidDir = S.steer > 0 ? 1 : -1; ev('skid_start'); }
      else if (!sk && S.skid) { S.skid = 0; ev('skid_end', { t: +S.skidTime.toFixed(3) }); if (S.skidTime >= P.skidMinTime) { S.boost = P.boostTime; ev('boost'); } }
      if (S.skid) S.skidTime += dt;
      if (S.boost > 0) S.boost -= dt;
      const dTarget = S.skid ? -S.skidDir * P.driftAngle / DEG * S.skidAmt : 0;   // body yaw offset (deg), into the turn; the chase camera follows it
      S.drift += (dTarget - S.drift) * (1 - Math.exp(-dt / (S.skid ? P.driftTau : P.driftTauOff)));
      { const spk = Math.abs(S.drift) > (S.sparks ? P.sparkOff : P.sparkOn) && S.speed > 5 ? 1 : 0; if (spk !== S.sparks) { S.sparks = spk; ev(spk ? 'sparks_on' : 'sparks_off'); } }
      // speed
      let vmax = P.vmax * (on ? 1 : P.offroadVmaxMul); if (nit) vmax *= P.nitroVmaxMul; if (S.boost > 0) vmax *= P.boostVmaxMul; if (S.zip > 0) vmax *= P.zipperVmaxMul;
      let v = S.speed;
      if (brake) { if (v > 0) v = Math.max(0, v - P.brake * dt); else v = Math.max(-P.reverseMax, v - P.accel * 0.5 * dt); }
      else {
        if (v < vmax) { let a = acc * P.accel * (1 - v / vmax); if (nit) a += P.nitroAccel * (1 - v / vmax); if (S.boost > 0) a += P.boostAccel * (1 - v / vmax); if (S.zip > 0) a += P.zipperAccel * (1 - v / vmax); v += a * dt; }
        if (acc < 1) { const dec = (P.drag * Math.abs(v) + P.roll) * (1 - acc) * dt; v = v > 0 ? Math.max(0, v - dec) : Math.min(0, v + dec); }
        if (v > vmax) v = Math.max(vmax, v - (v - vmax) * P.overDrag * dt - 0.5 * dt);
      }
      // steering
      const yr = S.steer * Math.min(P.maxYawRate, Math.abs(v) / P.minTurnRadius) * (S.skid ? 1 + (P.skidYawMul - 1) * S.skidAmt : 1) * (v < 0 ? -1 : 1);
      S.vyaw = -yr / DEG; S.yaw += S.vyaw * dt;
      S.vdir += angDiff(S.yaw, S.vdir) * (P.slipTau > 1e-6 ? 1 - Math.exp(-dt / P.slipTau) : 1);
      const yw = S.vdir * DEG; let nx = S.x + Math.sin(yw) * v * dt, nz = S.z + Math.cos(yw) * v * dt;
      // collisions
      let hit = false;
      if (P.collide && cols.length) {
        const gx = Math.floor(nx / CELL), gz = Math.floor(nz / CELL), kr = P.kartRadius;
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
          const lst = grid.get((gx + a) * 73856093 ^ (gz + b) * 19349663); if (!lst) continue;
          for (let j = 0; j < lst.length; j++) {
            const o = cols[lst[j]];
            if (o.k === 0) {
              const dx = nx - o.x, dz = nz - o.z, rr = o.r + kr, d2 = dx * dx + dz * dz;
              if (d2 < rr * rr) { const d = Math.sqrt(d2) || 1e-6; nx = o.x + dx / d * rr; nz = o.z + dz / d * rr; hit = true; }
            } else {
              const dx = nx - o.x, dz = nz - o.z, lx = dx * o.c - dz * o.s, lz = dx * o.s + dz * o.c;   // into box frame (rot about y)
              const ax = Math.abs(lx) - o.w, az = Math.abs(lz) - o.d;
              if (ax < kr && az < kr) {
                let px = lx, pz = lz;
                if (ax > az) px = (lx < 0 ? -1 : 1) * (o.w + kr); else pz = (lz < 0 ? -1 : 1) * (o.d + kr);
                nx = o.x + px * o.c + pz * o.s; nz = o.z - px * o.s + pz * o.c; hit = true;
              }
            }
          }
        }
      }
      if (hit) { if (!S.hitting) { v *= P.hitSpeedMul; ev('hit'); } else v = Math.min(v, P.vmax * 0.35); }
      S.hitting = hit;
      S.x = nx; S.z = nz; S.speed = v; S.speedFrac = Math.max(0, Math.min(1, Math.abs(v) / (P.vmax * P.gaugeMul)));   // clip gauge is full from about 62 m/s
      S.y = height(S.x, S.z); slope(1 - Math.exp(-dt / P.suspTau));
      S.wheelRot += v * dt / P.wheelR;
      // items
      for (let i = 0; i < items.length; i++) {
        if (takenArr[i]) continue; const it = items[i], dx = it.x - S.x, dz = it.z - S.z;
        const pr = it.t === 'banana' ? P.bananaRadius : P.pickupRadius;
        if (dx * dx + dz * dz < pr * pr && Math.abs((it.y == null ? S.y : it.y) - S.y) < 2.5) {
          takenArr[i] = 1;
          if (it.t === 'banana') { S.spin = P.bananaTime; S.speed *= P.bananaSpeedMul; ev('banana', { item: i }); }
          else { S.nitro = Math.min(1, S.nitro + (it.amt != null ? it.amt : it.t === 'nitro_big' ? P.nitroBig : P.nitroSmall)); ev('pickup', { item: i, kind: it.t }); }
        }
      }
      // camera (lagged)
      S.cyaw += angDiff(S.yaw + P.camDriftK * S.drift, S.cyaw) * (1 - Math.exp(-dt / P.camYawTau));
      const kp = 1 - Math.exp(-dt / P.camPosTau); S.cx += (S.x - S.cx) * kp; S.cz += (S.z - S.cz) * kp;
      S.cy += (S.y - S.cy) * (1 - Math.exp(-dt / P.camYTau));
      S.cpitch += (S.pitch - S.cpitch) * (1 - Math.exp(-dt / P.camPitchTau)); S.croll += (S.roll - S.croll) * (1 - Math.exp(-dt / P.camRollTau)); S.cspeed += (S.speed - S.cspeed) * (1 - Math.exp(-dt / P.camDistTau));
      const fk = (nit || S.boost > 0 || S.zip > 0) ? 1 : 0; S.fovK += (fk - S.fovK) * (1 - Math.exp(-dt / P.camFovTau));
      return S;
    }
    function camera() {
      const cy = S.cyaw * DEG, sx = Math.sin(cy), cz = Math.cos(cy);
      const D = Math.max(P.camDistMin, P.camDist + P.camDistV * Math.max(0, S.cspeed));
      const cp = S.cpitch * DEG * P.camRigid;   // camera rig is fixed in the kart's pitched frame: lower behind the kart on climbs, higher on descents
      let x = S.cx - sx * D, z = S.cz - cz * D, y = S.cy + P.camHeight * Math.cos(cp) - D * Math.sin(cp);
      const g = height(x, z) + P.camMinAbove; if (y < g) y = g;
      const tx = S.cx, ty = S.cy + P.camLookUp, tz = S.cz, dx = tx - x, dy = ty - y, dz = tz - z;
      return { x, y, z, yaw: Math.atan2(dx, dz) / DEG, pitch: (P.camPitchFixed != null ? P.camPitchFixed : Math.atan2(dy, Math.hypot(dx, dz)) / DEG + P.camPitchOff) + P.camSlopeK * S.cpitch, roll: P.camRollK * S.croll, fov: P.camFov + P.camFovBoost * S.fovK };
    }
    const NUM = ['x', 'y', 'z', 'yaw', 'pitch', 'roll', 'speed', 'steer', 'nitro', 'skid', 'skidTime', 'skidDir', 'boost', 'spin', 'drift', 'clock', 'clock0', 'frame', 'wheelRot', 'vyaw', 'ri', 'progress', 'fovK', 'cyaw', 'cx', 'cy', 'cz', 'vdir', 'cpitch', 'croll', 'cspeed', 'skidAmt', 'zip', 'speedFrac', 'sparks'];
    function get() { const a = new Float64Array(NUM.length + 4); for (let i = 0; i < NUM.length; i++) a[i] = S[NUM[i]] || 0; a[NUM.length] = S.onRoad ? 1 : 0; a[NUM.length + 1] = S.nitroOn ? 1 : 0; a[NUM.length + 2] = S.hitting ? 1 : 0; a[NUM.length + 3] = S.events.length; return { a, t: takenArr.slice(), item: S.item }; }
    function set(s) { const a = s.a; for (let i = 0; i < NUM.length; i++) S[NUM[i]] = a[i]; S.onRoad = !!a[NUM.length]; S.nitroOn = !!a[NUM.length + 1]; S.hitting = !!a[NUM.length + 2]; S.events.length = a[NUM.length + 3]; takenArr.set(s.t); S.item = s.item || null; }
    function pub() { return { x: S.x, y: S.y, z: S.z, yaw: S.yaw, pitch: S.pitch, roll: S.roll, speed: S.speed, steer: S.steer, nitro: S.nitro, skid: S.skid, skidTime: S.skidTime, boost: S.boost > 0 ? S.boost : 0, spin: S.spin > 0 ? S.spin : 0, drift: S.drift, nitroOn: S.nitroOn, onRoad: S.onRoad, clock: S.clock, frame: S.frame, progress: S.progress, wheelRot: S.wheelRot, vdir: S.vdir, skidAmt: S.skidAmt, sparks: S.sparks, item: S.item, zip: S.zip > 0 ? S.zip : 0, speedFrac: S.speedFrac }; }
    const sim = { P, state: S, reset, step, camera, get, set, pub, height, cls, roadNearest, items, taken: takenArr, colliders: cols };
    reset(null);
    return sim;
  }
  return { defaults, create, angDiff };
});
