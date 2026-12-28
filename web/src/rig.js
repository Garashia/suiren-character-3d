// 骨を動かす。ポーズは「体の軸での回転」と「手首の行き先」で書き、揺れ物（髪・燕尾・片マント）はばねで追わせる。
// 軸は three.js の向き: x = 本人の左、y = 上、z = 前。長さは m
import * as THREE from 'three';
const V = (x, y, z) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion(), D2R = Math.PI / 180;
const eul = (a) => new THREE.Quaternion().setFromEuler(new THREE.Euler(a[0] * D2R, a[1] * D2R, a[2] * D2R, 'YXZ'));
const FING = ['Index', 'Middle', 'Ring', 'Little'];

// rel: 骨ごとの回転（度）。hand: 手首の位置と、指先・手のひらの向き。curl: 指の曲げ
export const POSES = {
  A: {},
  Stand: { rel: { Hips: [0, 0, 1.2], Spine: [0, 0, -1], Chest: [-1, 0, -.6], Neck: [1, 0, .4], Head: [1, 0, -1], UpperLeg_L: [0, 4, 1.5], UpperLeg_R: [0, -5, -2], Foot_L: [0, 6, 0], Foot_R: [0, -8, 0] },
    hand: { L: { at: [.272, .815, .06], pole: [.5, -.2, -1], f: [.10, -1, .16], p: [-1, -.1, .12] }, R: { at: [-.272, .815, .06], pole: [-.5, -.2, -1], f: [-.10, -1, .16], p: [1, -.1, .12] } }, curl: { L: 18, R: 18 } },
  Hip: { rel: { Hips: [0, -8, 3], Spine: [0, 3, -2.4], Chest: [-2, 4, -2], Neck: [1, 4, 1], Head: [2, 6, 3], UpperLeg_L: [-4, 14, 5], LowerLeg_L: [6, 0, 0], UpperLeg_R: [0, -2, -3], Foot_L: [0, 8, 0], Foot_R: [0, -10, 0] },
    hand: { L: { at: [.272, .815, .05], pole: [.5, -.2, -1], f: [.08, -1, .14], p: [-1, -.1, .15] }, R: { at: [-.185, 1.085, .115], pole: [-1, -.1, -.35], f: [.62, -.30, .72], p: [.60, -.1, -.80] } }, curl: { L: 20, R: 34 } },
  Bow: { rel: { Hips: [9, 0, 0], Spine: [11, 0, 0], Chest: [9, 0, 0], Neck: [5, 0, 0], Head: [6, 0, 0], UpperLeg_L: [-9, 5, 1], UpperLeg_R: [-11, -4, -1], LowerLeg_R: [4, 0, 0], Foot_L: [0, 5, 0], Foot_R: [0, -6, 0] },
    hand: { R: { at: [-.015, 1.265, .205], pole: [-1, -.75, .1], f: [.93, .34, -.10], p: [.10, -.05, -1] }, L: { at: [.36, .90, -.26], pole: [.5, .2, -1], f: [.16, -1, -.42], p: [-1, -.1, .1] } }, curl: { L: 16, R: 10 } },
  Invite: { rel: { Hips: [2, 6, -1], Spine: [3, 3, 0], Chest: [3, 5, 1], Neck: [2, -4, 0], Head: [3, -6, -3], UpperLeg_L: [-3, 4, 2], UpperLeg_R: [2, -6, -3], Foot_L: [0, 4, 0], Foot_R: [0, -10, 0] },
    hand: { R: { at: [-.40, 1.15, .37], pole: [-.5, -1, -.3], f: [-.50, .06, .86], p: [.10, 1, -.05] }, L: { at: [.03, 1.225, .20], pole: [1, -.75, .1], f: [-.93, .30, -.10], p: [-.10, -.05, -1] } }, curl: { L: 12, R: 14 } },
  Think: { rel: { Hips: [0, 5, -2], Spine: [0, 2, 1], Chest: [1, 3, 1], Neck: [2, -2, 0], Head: [3, -5, 4], UpperLeg_L: [0, 3, 2], UpperLeg_R: [-3, -10, -4], LowerLeg_R: [5, 0, 0], Foot_L: [0, 5, 0], Foot_R: [0, -9, 0] },
    hand: { R: { at: [-.085, 1.395, .215], pole: [-.5, -1, .1], f: [.42, .80, -.35], p: [.55, -.1, -.82] }, L: { at: [-.115, 1.145, .215], pole: [1, -.6, .1], f: [-.97, .12, .05], p: [.0, .1, -1] } }, curl: { L: 26, R: 48 } },
  Wave: { rel: { Hips: [0, 0, -1.5], Spine: [0, 0, 1], Chest: [-1, -2, 1.5], Neck: [0, 0, 1], Head: [1, 0, 4], UpperLeg_L: [0, 4, 2], UpperLeg_R: [0, -5, -2], Foot_L: [0, 6, 0], Foot_R: [0, -8, 0] },
    hand: { R: { at: [-.375, 1.52, .20], pole: [-.6, -1, -.2], f: [-.12, 1, .05], p: [.05, .02, 1] }, L: { at: [.272, .815, .06], pole: [.5, -.2, -1], f: [.10, -1, .16], p: [-1, -.1, .12] } }, curl: { L: 18, R: 5 } },
};

// 横顔を、そのまま見せない。カメラが横へ回ったら、首と頭をカメラの側へ向けて斜め顔に見せる。
// 真横の顔は目と口が半分になり、鼻と顎の線だけになるので、いちばん表情が読めない。[体から見たカメラの角度, 顔から見たカメラの角度]（度）。真後ろへ回るにつれて元へ戻す
const CHEAT = [[0, 0], [40, 33], [65, 42], [90, 50], [120, 84], [150, 141], [180, 180]];
// 点の間は、行き過ぎず折れもしない 3 次曲線（単調）でつなぐ。首の動きの速さが途中で急に変わらない
const SLOPE = CHEAT.map((p, i) => { const s = (a, b) => (b[1] - a[1]) / (b[0] - a[0]), l = CHEAT[i - 1], n = CHEAT[i + 1]; if (!l) return 1; if (!n) return 1; const a = s(l, p), b = s(p, n); return 2 * a * b / (a + b); });
export const cheat = (az) => { const a = Math.min(Math.abs(az), 180), i = Math.max(1, CHEAT.findIndex((q) => q[0] >= a)), [p, q] = [CHEAT[i - 1], CHEAT[i]], h = q[0] - p[0], t = (a - p[0]) / h, u = 1 - t; return Math.sign(az) * (a - (p[1] * (1 + 2 * t) * u * u + q[1] * (3 - 2 * t) * t * t + h * t * u * (SLOPE[i - 1] * u - SLOPE[i] * t))); };

// 目もカメラの側へ寄せる量（-1〜1）。顔から見たカメラの角度で決める
export const glance = (r) => { const s = THREE.MathUtils.smoothstep, a = Math.abs(r); return Math.sign(r) * .9 * s(a, 8, 50) * (1 - s(a, 80, 112)); };

// 顔の向きごとの輪郭の補正（形は src/suiren/head.py の view_fields）。r: 顔の正面からカメラまでの角度、e: 見下ろす角度（度）。
// どこにも折れ目のない三角関数だけで決めるので、途中で形が切り替わらない。正面では 0
export const contour = (r, e = 0) => { const a = THREE.MathUtils.degToRad(r), t = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(e, -60, 60)), far = Math.abs(r) < 90 ? Math.sin(2 * a) ** 2 : 0; return { ViewL: r > 0 ? far : 0, ViewR: r < 0 ? far : 0, ViewSide: Math.sin(a) ** 6, ViewTilt: Math.sin(t) }; };

export class Rig {
  constructor(root) {
    this.root = root; root.updateMatrixWorld(true); this.b = {}; this.order = []; const inv = root.matrixWorld.clone().invert();
    root.traverse((o) => { if (!o.isBone) return; const m = inv.clone().multiply(o.matrixWorld), p = V(0, 0, 0), q = Q(), s = V(1, 1, 1); m.decompose(p, q, s); this.b[o.name] = { o, p, q, lp: o.position.clone(), lq: o.quaternion.clone(), parent: o.parent.isBone ? o.parent.name : null }; this.order.push(o.name); });
    for (const n of this.order) { const k = this.order.find((c) => this.b[c].parent === n); this.b[n].tail = k ? this.b[k].p.clone() : null; }
    this.poses = {}; for (const k in POSES) this.poses[k] = this.solve(POSES[k]); this.cur = 'Stand'; this.from = null; this.k = 1; this.q = {}; for (const n of this.order) this.q[n] = this.poses.Stand[n].clone(); this.rootY = 0; this.springs = []; this.extra = {};
    this.initSprings();
  }
  // 軍服の腕は、片マントのぶん左右の位置が 13 mm ずれている。私服ではそろえる（形は src/suiren/tailor.py の SHIFT）
  level(k) { for (const s of 'LR') { const b = this.b['Shoulder_' + s]; b.o.position.copy(b.lp).add(V(.012903 * k, 0, 0).applyQuaternion(this.b[b.parent].q.clone().invert())); } }
  // 頭から見たカメラの向き [左右, 見下ろし]（度）。ポーズや首の動きも入った、いまの顔に対する角度
  view(cam) { const h = this.b.Head, m = h.o.getWorldQuaternion(Q()).multiply(h.q.clone().invert()).invert(), d = cam.position.clone().sub(h.o.getWorldPosition(V(0, 0, 0))).applyQuaternion(m).normalize(); return [Math.atan2(d.x, d.z), Math.asin(d.y)].map(THREE.MathUtils.radToDeg); }
  // ポーズの書き方から、骨ごとの局所回転を出す
  solve(P) {
    const D = {}, W = {}, out = {}, rel = P.rel || {}, hand = P.hand || {}, b = this.b, abs = {};
    const place = (n) => { const x = b[n], pa = x.parent; W[n] = pa ? W[pa].clone().add(x.p.clone().sub(b[pa].p).applyQuaternion(D[pa])) : x.p.clone(); };
    for (const n of this.order) {
      const pa = b[n].parent; place(n); const base = pa ? D[pa] : Q(); D[n] = abs[n] ? abs[n].clone() : base.clone().multiply(rel[n] ? eul(rel[n]) : Q());
      const m = n.match(/^UpperArm_([LR])$/);
      if (m && hand[m[1]]) {
        const s = m[1], h = hand[s], c = D.Chest, S = W[n], cp = b.Chest.p, T = V(...h.at).sub(cp).applyQuaternion(c).add(W.Chest), l1 = b['LowerArm_' + s].p.distanceTo(b[n].p), l2 = b['Hand_' + s].p.distanceTo(b['LowerArm_' + s].p), d = T.clone().sub(S), L = Math.min(d.length(), (l1 + l2) * .999); d.normalize();
        const a = (l1 * l1 - l2 * l2 + L * L) / (2 * L), r = Math.sqrt(Math.max(l1 * l1 - a * a, 0)), po = V(...h.pole).applyQuaternion(c); po.addScaledVector(d, -po.dot(d)).normalize(); const E = S.clone().addScaledVector(d, a).addScaledVector(po, r), W2 = S.clone().addScaledVector(d, L);
        const u0 = b['LowerArm_' + s].p.clone().sub(b[n].p).normalize(), f0 = b['Hand_' + s].p.clone().sub(b['LowerArm_' + s].p).normalize(), u1 = E.clone().sub(S).normalize(), f1 = W2.clone().sub(E).normalize();
        const hb = (f, p) => { const y = f.clone().normalize(), z = p.clone().addScaledVector(y, -p.dot(y)).normalize(), x = y.clone().cross(z); return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z)); };
        const hd = hb(V(...h.f).applyQuaternion(c), V(...h.p).applyQuaternion(c)).multiply(hb(b['Middle1_' + s].p.clone().sub(b['Hand_' + s].p), V(0, 0, 1)).invert());
        const up = Q().setFromUnitVectors(u0, u1), lo0 = Q().setFromUnitVectors(f0.clone().applyQuaternion(up), f1).multiply(up);
        // 手首のねじれの半分を前腕で受ける
        const rq = hd.clone().multiply(lo0.clone().invert()), tw = new THREE.Quaternion(f1.x * (rq.x * f1.x + rq.y * f1.y + rq.z * f1.z), f1.y * (rq.x * f1.x + rq.y * f1.y + rq.z * f1.z), f1.z * (rq.x * f1.x + rq.y * f1.y + rq.z * f1.z), rq.w).normalize();
        abs[n] = up; abs['LowerArm_' + s] = Q().slerp(tw, .6).multiply(lo0); abs['Hand_' + s] = hd; D[n] = up.clone();
      }
      const f = n.match(/^(Index|Middle|Ring|Little|Thumb)([123])_([LR])$/);
      if (f && P.curl) { const s = f[3], hq = D['Hand_' + s], t = f[1] === 'Thumb', fd = b['Middle1_' + s].p.clone().sub(b['Hand_' + s].p).normalize(), ax = fd.clone().cross(V(0, 0, 1)).normalize(), i = FING.indexOf(f[1]), an = (P.curl[s] || 0) * (t ? .35 : 1 + i * .12) * (f[2] === '1' ? .9 : 1.05); D[n] = base.clone().multiply(new THREE.Quaternion().setFromAxisAngle(ax, an * D2R)); if (t && f[2] === '1') D[n].multiply(new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1), (s === 'L' ? -1 : 1) * Math.min(30, 8 + (P.curl[s] || 0) * .5) * D2R)); }
    }
    for (const n of this.order) if (n.startsWith('Cape')) D[n] = D.Shoulder_L.clone().slerp(D.UpperArm_L, n.endsWith('1') ? .55 : .8);          // 片マントは上腕に乗る
    for (const n of this.order) { const pa = b[n].parent, w = D[n].clone().multiply(b[n].q), pw = pa ? D[pa].clone().multiply(b[pa].q) : null; out[n] = pw ? pw.invert().multiply(w) : b[n].lq.clone().premultiply(D[n]); }
    return out;
  }
  set(name, time = .8) { if (!this.poses[name] || name === this.cur) return; this.from = {}; for (const n of this.order) this.from[n] = this.q[n].clone(); this.cur = name; this.k = time > 0 ? 0 : 1; this.t = time; }
  // 体の軸での小さな回転を、いまの姿勢へ足す
  nudge(n, a) { const x = this.b[n], pq = x.o.parent.getWorldQuaternion(Q()), rq = this.root.getWorldQuaternion(Q()).invert(), w = rq.multiply(pq), r = w.clone().invert().multiply(eul(a)).multiply(w); x.o.quaternion.premultiply(r); }
  initSprings() {
    const add = (list, o) => list.forEach((n, i) => { const x = this.b[n]; if (!x) return; const ch = this.order.find((c) => this.b[c].parent === n && c.startsWith(n.replace(/\d$/, ''))), tail = ch ? this.b[ch].p : x.p.clone().add(V(0, -.14, 0).add(V(0, 0, 0))); this.springs.push({ n, len: tail.distanceTo(x.p), axis: tail.clone().sub(x.p).applyQuaternion(x.q.clone().invert()).normalize(), d0: tail.clone().sub(x.p).normalize(), out: V(tail.x, 0, tail.z).sub(V(this.b.Head.p.x, 0, this.b.Head.p.z)).normalize(), hang: o.hang || 0, stiff: o.stiff, drag: o.drag, limit: o.limit, leg: o.leg, cape: o.cape, cur: null, prev: null }); });
    for (const k of ['FL', 'SL', 'BL', 'B', 'BR', 'SR', 'FR']) add([`Skirt${k}1`, `Skirt${k}2`, `Skirt${k}3`], { stiff: 30, drag: .16, limit: 34, leg: true });
    for (const k of 'FSB') add([`Cape${k}1`, `Cape${k}2`], { stiff: 34, drag: .15, limit: 26, cape: true });
    // 髪: 揺れの速さは、垂れた束の振り子（1.5 g / L）と毛の硬さ（12.4 g l³ / L⁴。l は毛が自分の硬さで立てる長さ、約 4.5 cm）の和から出す
    const g = 9.81, l = .045, w2 = (L) => 1.5 * g / L + 12.4 * g * l ** 3 / L ** 4;
    for (const k of ['F', 'R', 'L', 'BR', 'BL']) [1, 2].forEach((i) => add([`Hair${k}${i}`], { stiff: w2(k === 'F' ? .09 : .115) / 4, drag: .17, hang: (k === 'F' ? .7 : 1) * (i === 1 ? .22 : .62), limit: (k === 'F' ? 7 : 11) * i }));
  }
  springStep(dt, wind) {
    const rq = Q(), wq = Q(), wp = V(0, 0, 0), leg = {};
    for (const s of 'LR') { const a = this.b['UpperLeg_' + s].o.getWorldPosition(V(0, 0, 0)), c = this.b['LowerLeg_' + s].o.getWorldPosition(V(0, 0, 0)), d = this.b['Foot_' + s].o.getWorldPosition(V(0, 0, 0)); leg[s] = [a, c, d]; }
    const rootQ = this.root.getWorldQuaternion(Q()), headQ = this.b.Head.o.getWorldQuaternion(Q()).multiply(this.b.Head.q.clone().invert()), hr = rootQ.clone().invert().multiply(headQ), yaw = rootQ.clone().multiply(new THREE.Quaternion(0, hr.y, 0, hr.w).normalize());
    for (const s of this.springs) {
      const x = this.b[s.n], o = x.o; o.quaternion.copy(this.q[s.n]); o.parent.updateWorldMatrix(false, false); o.updateMatrix(); o.updateMatrixWorld(true); o.getWorldPosition(wp); o.getWorldQuaternion(wq); const dir = s.axis.clone().applyQuaternion(wq), aim = s.hang ? dir.clone().lerp(s.d0.clone().applyQuaternion(yaw), s.hang).normalize() : dir, rest = wp.clone().addScaledVector(aim, s.len);         // 頭が傾いたら、長い束ほど重さで真下へ垂れる
      if (!s.cur) { s.cur = rest.clone(); s.prev = rest.clone(); }
      if (dt > 0) {
        const vel = s.cur.clone().sub(s.prev).multiplyScalar(Math.pow(1 - s.drag, dt * 60)), nx = s.cur.clone().add(vel).addScaledVector(rest.clone().sub(s.cur), Math.min(1, s.stiff * dt * dt * 4)); nx.addScaledVector(wind, dt * dt * (s.leg ? 1 : .55)); s.prev.copy(s.cur); s.cur.copy(nx);
      }
      if (s.leg) for (const k of 'LR') for (let i = 0; i < 2; i++) { const [a, c] = [leg[k][i], leg[k][i + 1]], ab = c.clone().sub(a), t = THREE.MathUtils.clamp(s.cur.clone().sub(a).dot(ab) / ab.lengthSq(), 0, 1), q = a.clone().addScaledVector(ab, t), d = s.cur.clone().sub(q), R = i ? .075 : .10; if (d.length() < R) s.cur.copy(q).addScaledVector(d.normalize(), R); }
      if (s.cape) { const a = this.b.UpperArm_L.o.getWorldPosition(V(0, 0, 0)), c = this.b.LowerArm_L.o.getWorldPosition(V(0, 0, 0)), h = this.b.Hand_L.o.getWorldPosition(V(0, 0, 0)); for (const [p, q] of [[a, c], [c, h]]) { const ab = q.clone().sub(p), t = THREE.MathUtils.clamp(s.cur.clone().sub(p).dot(ab) / ab.lengthSq(), 0, 1), k = p.clone().addScaledVector(ab, t), d = s.cur.clone().sub(k); if (d.length() < .078) s.cur.copy(k).addScaledVector(d.normalize(), .078); } }
      if (s.hang) { const u = s.out.clone().applyQuaternion(headQ), d = s.cur.clone().sub(wp).addScaledVector(dir, -s.len).dot(u); if (d < -.002) s.cur.addScaledVector(u, -.002 - d); }         // 髪は頭と頬の中へは入らない
      const nd = s.cur.clone().sub(wp).normalize(), an = dir.angleTo(nd) / D2R; if (an > s.limit) nd.copy(dir.clone().lerp(nd, s.limit / an).normalize()); s.cur.copy(wp).addScaledVector(nd, s.len);
      rq.setFromUnitVectors(dir, nd); const pq = o.parent.getWorldQuaternion(Q()); o.quaternion.copy(pq.invert().multiply(rq.multiply(wq))); o.updateMatrix(); o.updateMatrixWorld(true);
    }
  }
  update(dt, t, { idle = 1, look = [0, 0], wind = V(0, 0, 0), wave = false, turn = 0 } = {}) {
    if (this.k < 1) { this.k = Math.min(1, this.k + dt / this.t); const e = this.k * this.k * (3 - 2 * this.k); for (const n of this.order) this.q[n].slerpQuaternions(this.from[n], this.poses[this.cur][n], e); } else for (const n of this.order) this.q[n].copy(this.poses[this.cur][n]);
    const spring = new Set(this.springs.map((s) => s.n)); for (const n of this.order) if (!spring.has(n) || dt === 0) this.b[n].o.quaternion.copy(this.q[n]);
    this.root.updateMatrixWorld(true); const br = Math.sin(t * 1.55) * idle, sw = Math.sin(t * .62) * idle;
    this.nudge('Spine', [.25 * br, .5 * sw, .35 * sw]); this.nudge('Chest', [-.9 * br, 0, -.3 * sw]); this.nudge('Shoulder_L', [0, 0, .7 * br]); this.nudge('Shoulder_R', [0, 0, -.7 * br]); this.nudge('Neck', [.4 * br - look[1] * 5, look[0] * 7, 0]); this.nudge('Head', [.3 * br - look[1] * 7, look[0] * 11, .5 * Math.sin(t * .47) * idle]);
    if (turn) { this.nudge('Chest', [0, turn * .10, 0]); this.nudge('Neck', [0, turn * .36, 0]); this.nudge('Head', [0, turn * .54, 0]); }
    if (this.cur === 'Wave') { this.nudge('LowerArm_R', [0, 0, Math.sin(t * 6) * 11 * this.k]); this.nudge('Hand_R', [0, 0, Math.sin(t * 6 - .6) * 7 * this.k]); }
    this.root.updateMatrixWorld(true); this.springStep(dt, wind);
  }
  settle(t = 0, o = {}) { for (let i = 0; i < 90; i++) this.update(1 / 60, t, o); }
}
