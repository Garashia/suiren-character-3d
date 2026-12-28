// 確認用: 決まった角度の正投影・透視投影の絵を撮る（tools/shot.mjs から使う）
import * as THREE from 'three';
import { loadModel } from './model.js';
import { light } from './toon.js';
import { Rig, cheat, glance, contour } from './rig.js';
import { Volume } from './volume.js';
import { Wardrobe, FITS } from './fits.js';
const renderer = new THREE.WebGLRenderer({ antialias: !location.search.includes('flat'), preserveDrawingBuffer: true }); renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
document.body.style.margin = 0; document.body.append(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(1, 1, 1);
window.THREE = THREE;
window.ready = (async () => { const info = await (await fetch('/model/info.json')).json(); const m = await loadModel('/model/', info); scene.add(m.root); window.model = m; if (m.root.getObjectByProperty('isBone', true)) window.rig = new Rig(m.root); window.vol = new Volume(renderer, scene, m, window.rig); window.closet = window.rig && new Wardrobe(m, window.rig, '/model/fit/', false); window.FITS = FITS; return true; })();
// 私服を選ぶ時は、先に await window.wear(名前, 色) を呼ぶ
window.wear = (n = 'uniform', c) => window.closet ? window.closet.wear(n, c) : true;
// az: カメラが回りこむ角度（+ で本人の左側）、el: 見上げ・見下ろし、scale: 画面の縦に入る長さ (m)
window.shot = ({ w = 800, h = 800, az = 0, el = 0, target = [0, 1.5, 0], scale = .4, fov = 0, face = {}, hide = [], only = null, line = 1, pose = 'A', look = [0, 0], turn = null, bg = '#ffffff', outline = true, mat = {}, shape = true }) => {
  scene.background = new THREE.Color().setStyle(bg, THREE.LinearSRGBColorSpace);
  renderer.setSize(w, h, false); renderer.domElement.style.width = w + 'px'; renderer.domElement.style.height = h + 'px';
  if (window.rig) { const r = window.rig; r.set(pose, 0); r.k = 1; if (pose === 'A') { for (const n of r.order) r.b[n].o.quaternion.copy(r.b[n].lq); r.root.updateMatrixWorld(true); } else r.settle(0, { idle: 0, look, turn: turn === null ? cheat(az) : turn }); }
  const eye = pose !== 'A' && turn === null ? glance(az - cheat(az)) : 0;
  light.uGaze.value.set((look[0] + eye) * .0024, look[1] * .0012); window.model.setFace(face); light.uLine.value = line;
  for (const o of [...window.model.meshes, ...window.model.lines]) { const n = o.name.replace(/_line$/, ''); o.visible = !o.userData.off && (outline || !o.name.endsWith('_line')) && (only ? only.some((q) => n.includes(q)) : !hide.some((q) => n.includes(q))); }
  const a = az * Math.PI / 180, e = el * Math.PI / 180, d = new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)), t = new THREE.Vector3(...target);
  let cam; if (fov) { const r = scale / 2 / Math.tan(fov * Math.PI / 360); cam = new THREE.PerspectiveCamera(fov, w / h, Math.max(.01, r - 2), r + 3); cam.position.copy(t).addScaledVector(d, r); light.uPix.value = 2 * Math.tan(fov * Math.PI / 360) / h; }
  else { cam = new THREE.OrthographicCamera(-scale * w / h / 2, scale * w / h / 2, scale / 2, -scale / 2, .01, 50); cam.position.copy(t).addScaledVector(d, 6); light.uPix.value = scale / h; }
  cam.lookAt(t); if (window.rig && shape) window.model.setFace({ ...face, ...contour(...window.rig.view(cam)) });
  const back = []; for (const [n, q] of Object.entries(mat)) for (const [k, v] of Object.entries(q)) { const u = window.model.materials[n]?.uniforms[k]; if (!u) continue; const o = u.value; back.push(() => { u.value = o; }); u.value = Array.isArray(v) ? new THREE.Vector3(...v) : v; }      // 材質の値をその絵だけ変える（陰影の切り分け用）
  window.vol.render(cam); back.forEach((r) => r()); return true;
};
