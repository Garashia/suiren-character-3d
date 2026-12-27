// 確認用: 決まった角度の正投影・透視投影の絵を撮る（tools/shot.mjs から使う）
import * as THREE from 'three';
import { loadModel } from './model.js';
import { light } from './toon.js';
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }); renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
document.body.style.margin = 0; document.body.append(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(1, 1, 1);
window.ready = (async () => { const info = await (await fetch('/model/info.json')).json(); const m = await loadModel('/model/', info); scene.add(m.root); window.model = m; return true; })();
// az: カメラが回りこむ角度（+ で本人の左側）、el: 見上げ・見下ろし、scale: 画面の縦に入る長さ (m)
window.shot = ({ w = 800, h = 800, az = 0, el = 0, target = [0, 1.5, 0], scale = .4, fov = 0, face = {}, hide = [], only = null, line = 1, flat = false }) => {
  renderer.setSize(w, h, false); renderer.domElement.style.width = w + 'px'; renderer.domElement.style.height = h + 'px';
  window.model.setFace(face); light.uLine.value = line;
  for (const o of [...window.model.meshes, ...window.model.lines]) { const n = o.name.replace(/_line$/, ''); o.visible = only ? only.some((q) => n.includes(q)) : !hide.some((q) => n.includes(q)); }
  const a = az * Math.PI / 180, e = el * Math.PI / 180, d = new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)), t = new THREE.Vector3(...target);
  let cam; if (fov) { const r = scale / 2 / Math.tan(fov * Math.PI / 360); cam = new THREE.PerspectiveCamera(fov, w / h, .01, 50); cam.position.copy(t).addScaledVector(d, r); light.uPix.value = 2 * Math.tan(fov * Math.PI / 360) / h; }
  else { cam = new THREE.OrthographicCamera(-scale * w / h / 2, scale * w / h / 2, scale / 2, -scale / 2, .01, 50); cam.position.copy(t).addScaledVector(d, 6); light.uPix.value = scale / h; }
  cam.lookAt(t); renderer.render(scene, cam); return true;
};
