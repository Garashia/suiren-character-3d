// 公開ページのビューアー
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadModel } from './model.js';
import { light } from './toon.js';
import { Rig, cheat, glance, contour } from './rig.js';
import { Volume } from './volume.js';
import { Wardrobe, FITS, chip } from './fits.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const FACE = { Neutral: {}, Smile: { Smile: 1.7, HalfLid: .3, BrowUp: .35 }, Joy: { Joy: 1, Laugh: .8, BrowUp: .5 }, Calm: { HalfLid: 1.15, Smile: .5 }, Wink: { Wink_L: 1, Smile: 1.6, BrowUp: .3 }, Angry: { BrowAngry: 1.8, EyeAngry: 1.1, Frown: 1.5 }, Sad: { BrowSad: 1.9, EyeSad: 1.2, Frown: 1.4 }, Surprise: { Wide: 1, BrowUp: 1.3, O: .8 }, Vacant: { Vacant: 1, BrowSad: .7 }, Talk: {} };
const VIEW = { full: [[0, .93, 0], 5.15, 0, 2], bust: [[0, 1.42, 0], 2.05, 0, 0], face: [[0, 1.60, 0], .98, 0, 0], side: [[0, .93, 0], 5.15, 90, 2], back: [[0, .93, 0], 5.15, 180, 2] };
const still = matchMedia('(prefers-reduced-motion: reduce)').matches, small = Math.min(innerWidth, innerHeight) < 700 || matchMedia('(pointer: coarse)').matches;
const S = { face: 'Neutral', sway: !still, look: true, turn: 0, eye: 0, spin: false, wind: false, gaze: [0, 0], aim: [0, 0] };
const stage = $('#stage'), status = $('#status');
const fail = (m) => { status.textContent = m; document.body.classList.add('nogl'); $$('[data-pose],[data-face],[data-toggle],[data-fit],[data-color]').forEach((b) => { b.disabled = true; }); $$('[data-view]').forEach((b) => { b.disabled = !b.dataset.img; b.onclick = () => { $('#poster').src = b.dataset.img; press('[data-view]', b); }; }); };
const press = (sel, b) => $$(sel).forEach((q) => q.setAttribute('aria-pressed', q === b));

// 服装と色のボタン
const box = (el, items) => el.replaceChildren(...items.map(([k, v, text, chips]) => { const b = document.createElement('button'); b.dataset[k] = v; b.setAttribute('aria-pressed', false); if (chips) { const i = document.createElement('i'); i.style.setProperty('--a', chips[0]); i.style.setProperty('--b', chips[1]); b.append(i); } b.append(text); return b; }));
box($('#fits'), Object.entries(FITS).map(([k, f]) => ['fit', k, f.label])); $('[data-fit=uniform]').setAttribute('aria-pressed', true);

async function start() {
  let renderer; try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' }); } catch (e) { return fail('この端末では 3D を表示できないため、画像を表示しています'); }
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace; renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); $('#gl').append(renderer.domElement); renderer.domElement.setAttribute('aria-hidden', 'true');
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(22, 1, .1, 30), ctl = new OrbitControls(cam, renderer.domElement); Object.assign(ctl, { enableDamping: true, dampingFactor: .08, minDistance: .55, maxDistance: 8, enablePan: true, minPolarAngle: .95, maxPolarAngle: 2.2, zoomSpeed: .8 }); ctl.touches.TWO = THREE.TOUCH.DOLLY_PAN;
  const bg = document.createElement('canvas'); bg.width = bg.height = 256; { const c = bg.getContext('2d'), q = c.createRadialGradient(128, 78, 10, 128, 78, 235); q.addColorStop(0, '#eeeaf1'); q.addColorStop(1, '#cfc8d8'); c.fillStyle = q; c.fillRect(0, 0, 256, 256); } scene.background = new THREE.CanvasTexture(bg);
  let goal = null; const pose = (k) => { const [t, d, az, el] = VIEW[k], a = az * Math.PI / 180, e = el * Math.PI / 180, wide = Math.max(1, .62 / Math.min(cam.aspect, .62)), r = d * (k === 'full' || k === 'side' || k === 'back' ? Math.max(1, .56 / cam.aspect) : Math.max(1, .80 / cam.aspect)) * (wide > 1 ? 1 : 1), T = new THREE.Vector3(...t); return { t: T, p: T.clone().add(new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)).multiplyScalar(r)) }; };
  const resize = () => { const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); light.uPix.value = 2 * Math.tan(cam.fov * Math.PI / 360) / h; }; resize(); new ResizeObserver(() => { resize(); }).observe(stage);
  let view = new URLSearchParams(location.search).get('view') || 'full'; if (!VIEW[view]) view = 'full'; const v0 = pose(view); cam.position.copy(v0.p); ctl.target.copy(v0.t); ctl.update();
  status.textContent = 'モデルを読み込んでいます…'; const info = await (await fetch('model/info.json', { cache: 'no-cache' })).json(); const m = await loadModel('model/', info, small ? 'tex-s' : 'tex'); const rig = new Rig(m.root); scene.add(m.root); const vol = new Volume(renderer, scene, m, rig, small ? .5 : 1);
  const g = document.createElement('canvas'); g.width = g.height = 128; const x = g.getContext('2d'), gr = x.createRadialGradient(64, 64, 4, 64, 64, 64); gr.addColorStop(0, 'rgba(40,30,55,.42)'); gr.addColorStop(.55, 'rgba(40,30,55,.16)'); gr.addColorStop(1, 'rgba(40,30,55,0)'); x.fillStyle = gr; x.fillRect(0, 0, 128, 128);
  const sh = new THREE.Mesh(new THREE.PlaneGeometry(1.15, .8), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(g), transparent: true, depthWrite: false })); sh.rotation.x = -Math.PI / 2; sh.position.y = .001; scene.add(sh);
  press('[data-view]', $(`[data-view=${view}]`));
  $$('[data-view]').forEach((b) => { b.onclick = () => { view = b.dataset.view; goal = pose(view); press('[data-view]', b); }; }); ctl.addEventListener('start', () => { goal = null; });
  $$('[data-pose]').forEach((b) => { b.onclick = () => { rig.set(b.dataset.pose, .9); press('[data-pose]', b); }; });
  $$('[data-face]').forEach((b) => { b.onclick = () => { S.face = b.dataset.face; press('[data-face]', b); }; });
  $$('[data-toggle]').forEach((b) => { const k = b.dataset.toggle; b.setAttribute('aria-pressed', !!S[k]); b.onclick = () => { S[k] = !S[k]; b.setAttribute('aria-pressed', S[k]); if (k === 'look' && !S.look) S.aim = [0, 0]; }; });
  addEventListener('pointermove', (e) => { if (!S.look) return; const r = stage.getBoundingClientRect(); S.aim = [THREE.MathUtils.clamp((e.clientX - r.left) / r.width * 2 - 1, -1, 1), THREE.MathUtils.clamp(-((e.clientY - r.top) / r.height * 2 - .5), -1, 1)]; }, { passive: true });
  // 着替え。選んだ服はその時に読み込む。続けて押した時は、最後に選んだものだけを着る
  const closet = new Wardrobe(m, rig, 'model/fit/', small, info.fit), dye = {}; let busy = 0;
  const wear = async (n, c) => {
    const had = closet.now, id = ++busy, colors = FITS[n].colors; dye[n] = c || dye[n] || (colors && Object.keys(colors)[0]); press('[data-fit]', $(`[data-fit=${n}]`)); const wait = setTimeout(() => { if (id === busy) status.textContent = '着替えています…'; }, 150);
    try { if (!await closet.wear(n, dye[n])) return; } catch (e) { console.error(e); if (id === busy) { press('[data-fit]', $(`[data-fit=${had}]`)); status.textContent = '服を読み込めませんでした。もう一度選んでください'; } return; } finally { clearTimeout(wait); }
    if (id !== busy) return; status.textContent = ''; $('#colors').hidden = !colors; box($('#colors'), Object.entries(colors || {}).map(([k, v]) => ['color', k, k, chip(v)])); $$('[data-color]').forEach((b) => { b.setAttribute('aria-pressed', b.dataset.color === dye[n]); b.onclick = () => { dye[n] = b.dataset.color; closet.dye(n, dye[n]); press('[data-color]', b); }; });
  };
  $$('[data-fit]').forEach((b) => { b.onclick = () => wear(b.dataset.fit); });
  const cur = {}; let last = performance.now(), T = 0, blink = 2.2, talk = 0; const wind = new THREE.Vector3(), keys = new Set([...m.morphs.flatMap((o) => Object.keys(o.morphTargetDictionary)), ...Object.values(FACE).flatMap(Object.keys)]);
  const tick = (now) => {
    const dt = Math.min(.05, (now - last) / 1000); last = now; T += dt;
    if (goal) { const k = 1 - Math.exp(-dt * 5.5); cam.position.lerp(goal.p, k); ctl.target.lerp(goal.t, k); if (cam.position.distanceTo(goal.p) < .004) goal = null; }
    ctl.autoRotate = S.spin; ctl.autoRotateSpeed = 1.6; ctl.update(dt);
    // カメラが正面から外れたら、視線を追わせない
    const az = Math.atan2(cam.position.x - ctl.target.x, cam.position.z - ctl.target.z), f = S.look && !still ? THREE.MathUtils.smoothstep(Math.cos(az), .35, .8) * (1 - (cur.Vacant || 0)) : 0;            // 虚ろな時は、こちらを見ない
    for (const i of [0, 1]) S.gaze[i] += (S.aim[i] * f - S.gaze[i]) * (1 - Math.exp(-dt * 5)); 
    // 横からは、顔をカメラの側へ向ける（素直な横顔は見せない）。「こちらを見る」を切ると、体の向きのまま
    const deg = az * 180 / Math.PI, want = S.look ? cheat(deg) * (1 - (cur.Vacant || 0)) : 0, ek = 1 - Math.exp(-dt * (still ? 60 : 4.5)); S.turn += (want - S.turn) * ek; S.eye += ((S.look ? glance(deg - S.turn) * (1 - (cur.Vacant || 0)) : 0) - S.eye) * ek;
    light.uGaze.value.set(THREE.MathUtils.clamp(S.gaze[0] + S.eye, -1.1, 1.1) * .0024, S.gaze[1] * .0012);
    const w = S.wind ? 1 : .12; wind.set((Math.sin(T * 1.1) + .6 * Math.sin(T * 2.7 + 1)) * 5 * w, 0, (.9 + Math.sin(T * .8)) * 3.5 * w);
    rig.update(dt, T, { idle: S.sway ? 1 : 0, look: S.gaze, turn: S.turn, wind: S.sway || S.wind ? wind : wind.set(0, 0, 0) });
    const to = { ...FACE[S.face] }; if (S.face === 'Talk') { talk += dt; const q = ['A', 'I', 'U', 'E', 'O'], i = Math.floor(talk * 5.2) % 5, e = Math.sin((talk * 5.2 % 1) * Math.PI); to[q[(i * 3) % 5]] = .85 * e; }
    blink -= dt; if (blink < -.16) blink = 2 + Math.random() * 3.6; const b = blink < 0 && !still ? Math.sin(Math.min(1, -blink / .16) * Math.PI) : 0, shut = Math.max(cur.Joy || 0, cur.Wink_L || 0);
    for (const k of keys) { const v = to[k] || 0; cur[k] = (cur[k] || 0) + (v - (cur[k] || 0)) * (1 - Math.exp(-dt * (S.face === 'Talk' ? 24 : 11))); }
    const o = { ...cur }; if (b) { o.Blink = b * (1 - shut); for (const k of ['HalfLid', 'EyeAngry', 'EyeSad', 'Wide']) o[k] = (o[k] || 0) * (1 - b); } m.setFace({ ...o, ...contour(...rig.view(cam)) }); vol.render(cam);
  };
  renderer.setAnimationLoop(tick); document.body.classList.add('ready'); status.textContent = ''; window.suiren = { rig, m, cam, ctl, S, closet, wear }; const q0 = new URLSearchParams(location.search), f0 = q0.get('fit'); if (FITS[f0]) wear(f0, FITS[f0].colors?.[q0.get('color')] && q0.get('color'));
  document.addEventListener('visibilitychange', () => { last = performance.now(); });
}
start().catch((e) => { console.error(e); fail('読み込みに失敗したため、画像を表示しています'); });
