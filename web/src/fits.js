// 私服。形は 1 着ずつ別のファイルにあり、選んだ時に読み込む。布の色は役（表地・裏地・シャツ…）ごとの色見本で、絵は濃淡だけを持つ
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toon, outline } from './toon.js';

// 並びは src/suiren/tailor.py の ROLES と同じ
const ROLES = ['main', 'sub', 'shirt', 'accent', 'lining', 'leather', 'metal', 'satin', 'sole', 'skin'];
const BASE = { main: ['#34323c', '#5a5866'], sub: ['#34323c', '#5a5866'], shirt: ['#f1edee', '#d9d2da'], accent: ['#5b2a3a', '#8a5a66'], lining: ['#4a4152', '#4a4152'], leather: ['#2a2427', '#2a2427'], metal: ['#d0ab72', '#f2dcae'], satin: ['#2b2930', '#6b6878'], sole: ['#1b181b', '#1b181b'], skin: ['#efd6d0', '#efd6d0'] };
// 光沢の強さ、縁の明るさ
const LOOK = { main: [.10, .10], sub: [.10, .08], shirt: [.05, .02], accent: [.14, .06], lining: [.10, .04], leather: [.55, .16], metal: [.8, .12], satin: [.34, .10], sole: [.1, .06], skin: [0, 0] };
// [布の色, 柄の色]
export const FITS = {
  uniform: { label: '軍服' },
  suit: { label: '三つ揃い', colors: { 濃紺: { main: ['#2c3450', '#6f7ba0'], accent: ['#6b2f45', '#c79aa6'], lining: ['#5a4a72', '#5a4a72'] }, 墨: { main: ['#37353b', '#77747e'], accent: ['#3b4468', '#a9b2d6'], lining: ['#6a3042', '#6a3042'] }, 葡萄: { main: ['#4b2836', '#8d6474'], accent: ['#2f2b3c', '#a294bb'], lining: ['#2c2a36', '#2c2a36'] }, 銀鼠: { main: ['#a9a6b2', '#dcdae2'], accent: ['#4a3f66', '#a79bc9'], lining: ['#5b5470', '#5b5470'], leather: ['#4a3029', '#4a3029'] } } },
  tails: { label: '燕尾服', colors: { 黒: { main: ['#28262d', '#5d5a68'], sub: ['#f3efee', '#ddd6da'], satin: ['#302d37', '#5d5a68'] }, 夜空: { main: ['#232b48', '#4f5b86'], sub: ['#eceaf0', '#d3cfdc'], satin: ['#1c2138', '#4f5b86'], metal: ['#c9ccd6', '#ffffff'] }, 白: { main: ['#e9e4e6', '#cfc7d2'], sub: ['#cfc3dd', '#b6a7c9'], satin: ['#d9d0dd', '#cfc7d2'], lining: ['#8f80a8', '#8f80a8'], leather: ['#d9d3d6', '#d9d3d6'], sole: ['#8b7f86', '#8b7f86'] } } },
  coat: { label: 'ロングコート', colors: { 駱駝: { main: ['#b8936c', '#d8bb96'], sub: ['#2c2a30', '#2c2a30'], accent: ['#38353d', '#38353d'], lining: ['#6e5140', '#6e5140'], metal: ['#4a352a', '#6b5040'] }, 黒: { main: ['#2e2c34', '#55525f'], sub: ['#7d7990', '#7d7990'], accent: ['#2a282f', '#2a282f'], lining: ['#4b4262', '#4b4262'], metal: ['#1f1d22', '#3a3740'] }, 灰藤: { main: ['#8e88a3', '#b7b2c7'], sub: ['#efeaea', '#efeaea'], accent: ['#3b3947', '#3b3947'], lining: ['#5c5474', '#5c5474'], metal: ['#4e4860', '#6b6480'] } } },
  waistcoat: { label: 'ベスト', colors: { 黒: { main: ['#2f2d34', '#2f2d34'], sub: ['#35333b', '#35333b'], accent: ['#29272d', '#6a6674'], lining: ['#57506a', '#57506a'] }, 藤: { main: ['#33313b', '#33313b'], sub: ['#776c96', '#776c96'], accent: ['#2d2a38', '#9d92bd'], lining: ['#4a4360', '#4a4360'] }, 葡萄: { main: ['#33292e', '#33292e'], sub: ['#5e2b3c', '#5e2b3c'], accent: ['#352329', '#b98791'], shirt: ['#ece6e4', '#d5cdd0'], lining: ['#3a2630', '#3a2630'] } } },
  gown: { label: '夜会のドレス', colors: { 夜空: { main: ['#283256', '#56649a'], satin: ['#b9bddb', '#e6e8f6'], accent: ['#5a55b0', '#9b97e0'], lining: ['#1d2440', '#1d2440'], metal: ['#cfd3e2', '#ffffff'] }, 葡萄: { main: ['#5a2238', '#94506a'], satin: ['#3a1826', '#6d3a50'], accent: ['#8f2f4d', '#d88aa0'], lining: ['#3a1726', '#3a1726'] }, 黒: { main: ['#29272f', '#5b5768'], satin: ['#54496f', '#8b7fae'], accent: ['#6f5fae', '#b3a6e6'], lining: ['#1f1d24', '#1f1d24'] }, 藤: { main: ['#b3a8ce', '#e3dcf0'], satin: ['#f1ecf3', '#ffffff'], accent: ['#6c5fa6', '#b3a6e6'], lining: ['#8a7fae', '#8a7fae'] } } },
  smoking: { label: 'スモーキング', colors: { 葡萄酒: { main: ['#6a2234', '#8f4152'], sub: ['#2a282e', '#5a5764'], satin: ['#2c2930', '#6b6878'], accent: ['#3a2a33', '#c7a26e'], lining: ['#3a2430', '#3a2430'] }, 深緑: { main: ['#24473f', '#3f6a60'], sub: ['#2a282e', '#5a5764'], satin: ['#22262a', '#5c6670'], accent: ['#2e3a38', '#cfb27a'], lining: ['#1e302c', '#1e302c'] }, 菫: { main: ['#48397a', '#6b5aa0'], sub: ['#2a2834', '#5a5770'], satin: ['#28253a', '#665f8c'], accent: ['#2f2a48', '#c4b6ea'], lining: ['#2c2546', '#2c2546'] } } },
  swim: { label: '水着', look: { main: [0, .10] }, colors: { 紺: { main: ['#2b3558', '#e9e6ea'], accent: ['#eef0f4', '#4a5a90'], leather: ['#e6e1df', '#e6e1df'], sole: ['#b9a98e', '#b9a98e'] }, 藤: { main: ['#6d6296', '#d9d1ea'], accent: ['#f0ecf4', '#8d80b8'], leather: ['#e9e3e4', '#e9e3e4'], sole: ['#b9a98e', '#b9a98e'] }, 白: { main: ['#ebe7ea', '#8f86ae'], accent: ['#8c82b2', '#e8e2f2'], leather: ['#5a4a42', '#5a4a42'], sole: ['#d8cdb8', '#d8cdb8'] }, 黒: { main: ['#2b2930', '#7a7488'], accent: ['#3a3547', '#c9a874'], leather: ['#2f2b30', '#2f2b30'], sole: ['#d8cdb8', '#d8cdb8'] } } },
};
// 色見本（ボタンに出す色）: 表地と、差し色
export const chip = (c) => [c.main[0], (c.satin || c.sub || c.accent || c.main)[0]];
const rgb = (h) => { const n = parseInt(h.slice(1), 16); return new THREE.Vector3((n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255); };
// 影の色: 濃い布は深く青紫へ、淡い布は浅く
const shade = (c) => { const l = c.x * .3 + c.y * .59 + c.z * .11, k = THREE.MathUtils.smoothstep(l, .12, .8); return new THREE.Vector3(.64 + .20 * k, .61 + .19 * k, .74 + .14 * k); };
export function paint(mat, set = {}, look = {}) { const P = { ...BASE, ...set }, u = mat.uniforms; u.uPal.value = ROLES.map((r) => rgb(P[r][0])); u.uPat.value = ROLES.map((r) => rgb(P[r][1])); u.uPsh.value = ROLES.map((r) => r === 'skin' ? new THREE.Vector3(.88, .81, .82) : shade(rgb(P[r][0])));          // 腕と脚の影は、手と同じ色
  u.uPlk.value = ROLES.map((r) => new THREE.Vector2(...(look[r] || LOOK[r]))); }

export class Wardrobe {
  constructor(m, rig, base, small, mark) { Object.assign(this, { m, rig, base, small, mark: (n) => mark?.[n] ? '?v=' + mark[n] : '', got: {}, now: 'uniform', keep: [] }); this.own = [...m.meshes, ...m.lines].filter((o) => /^Suiren_(Uniform|Gold|Gem)/.test(o.name) || /^SU_(Cloth|ClothB|Gold|Gem)(_line)?$/.test(o.material.name)); }
  async load(n) {
    if (this.got[n]) return this.got[n];
    const [g, t] = await Promise.all([new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`${this.base}${n}.glb${this.mark(n)}`), new THREE.TextureLoader().loadAsync(`${this.base}${n}${this.small ? '-s' : ''}.webp${this.mark(n)}`)]); t.flipY = false;
    const src = []; g.scene.traverse((o) => { if (o.isSkinnedMesh) src.push(o); }); const mat = toon('SU_Fit', t), lm = outline('SU_Fit', t), all = [];
    for (const s of src) {                                         // 体と同じ骨へつなぎ替える
      const sk = new THREE.Skeleton(s.skeleton.bones.map((b) => this.rig.b[b.name].o), s.skeleton.boneInverses);
      for (const [k, q] of [['', mat], ['_line', lm]]) { const o = new THREE.SkinnedMesh(s.geometry, q); o.name = 'Fit_' + n + k; o.frustumCulled = false; if (k) o.renderOrder = -1; o.bind(sk, s.bindMatrix); all.push(o); }
    }
    return this.got[n] = { mat, all, tex: t };
  }
  // 着替える。読み込みが終わってから一度に入れ替えるので、途中で服が消えない
  async wear(n, color) {
    this.want = n; const f = n === 'uniform' ? null : await this.load(n); if (this.want !== n) return false;
    if (n !== this.now) {
      const { meshes, lines, root } = this.m, old = this.got[this.now]; if (old) for (const o of old.all) { root.remove(o); for (const L of [meshes, lines]) if (L.includes(o)) L.splice(L.indexOf(o), 1); }
      if (f) for (const o of f.all) { root.add(o); (o.name.endsWith('_line') ? lines : meshes).push(o); }
      for (const o of this.own) o.userData.off = !!f, o.visible = !f; this.now = n; this.rig.level(f ? 1 : 0);
      if (f) { this.keep = [n, ...this.keep.filter((q) => q !== n)]; for (const q of this.keep.splice(4)) { const d = this.got[q]; d.all.forEach((o) => o.geometry.dispose()); d.tex.dispose(); d.mat.dispose(); delete this.got[q]; } }      // 直前の 4 着だけ残す
    }
    if (f) this.dye(n, color); return true;
  }
  dye(n, color) { const c = FITS[n].colors, f = this.got[n]; if (f && c) paint(f.mat, c[color] || Object.values(c)[0], FITS[n].look); }
}
