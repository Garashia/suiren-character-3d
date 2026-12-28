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
  suit: { label: '三つ揃い', colors: { 濃紺: { main: ['#2c3450', '#6f7ba0'], accent: ['#6b2f45', '#c79aa6'], lining: ['#5a4a72', '#5a4a72'] }, 墨: { main: ['#37353b', '#77747e'], accent: ['#3b4468', '#a9b2d6'], lining: ['#6a3042', '#6a3042'] }, 銀鼠: { main: ['#a9a6b2', '#dcdae2'], accent: ['#4a3f66', '#a79bc9'], lining: ['#5b5470', '#5b5470'], leather: ['#4a3029', '#4a3029'] } } },
  tails: { label: '燕尾服', colors: { 黒: { main: ['#28262d', '#5d5a68'], sub: ['#f3efee', '#ddd6da'], satin: ['#302d37', '#5d5a68'] }, 夜空: { main: ['#232b48', '#4f5b86'], sub: ['#eceaf0', '#d3cfdc'], satin: ['#1c2138', '#4f5b86'], metal: ['#c9ccd6', '#ffffff'] }, 白: { main: ['#e9e4e6', '#cfc7d2'], sub: ['#cfc3dd', '#b6a7c9'], satin: ['#d9d0dd', '#cfc7d2'], lining: ['#8f80a8', '#8f80a8'], leather: ['#d9d3d6', '#d9d3d6'], sole: ['#8b7f86', '#8b7f86'] } } },
  swim: { label: '水着', look: { main: [0, .12], accent: [.22, .08] }, colors: { 黒銀: { chip: '#d6d9e6', main: ['#23222b', '#d6d9e6'], accent: ['#2a2833', '#c9ccda'], leather: ['#201e25', '#201e25'], metal: ['#c6cad8', '#ffffff'] }, 深藍: { chip: '#c3d6ee', main: ['#1d2a4c', '#c3d6ee'], accent: ['#24335c', '#bcd0ea'], leather: ['#1b2036', '#1b2036'], metal: ['#c9d2e2', '#ffffff'] }, 紫紺: { chip: '#dcd3f0', main: ['#372c58', '#dcd3f0'], accent: ['#2a2833', '#b9add8'], leather: ['#231f30', '#231f30'], metal: ['#cfc9de', '#ffffff'] }, 白銀: { chip: '#4a4468', main: ['#eceaf0', '#4a4468'], accent: ['#e4e1ec', '#8f8ab0'], leather: ['#d9d5e0', '#d9d5e0'], metal: ['#b9bdce', '#ffffff'], sole: ['#a5a1b0', '#a5a1b0'] } } },
  regalia: {
    label: '礼装',
    skinShade: [.92, .83, .82],
    look: { main: [.20, .12], sub: [.18, .09], shirt: [.46, .18], accent: [.22, .12], lining: [.16, .08], leather: [.62, .18], metal: [.92, .22], satin: [.95, .36], sole: [.12, .06], skin: [0, 0] },
    colors: {
      黒金: { chip: '#d8b26a', main: ['#1d1a24', '#d4ae62'], sub: ['#ece6e1', '#caa15b'], shirt: ['#1a1822', '#dcb468'], accent: ['#601830', '#aa7c52'], lining: ['#3b3352', '#a89ac8'], leather: ['#18161e', '#cfa862'], metal: ['#d8b26a', '#fff0c4'], satin: ['#2b2c72', '#a8b4ff'], sole: ['#141218', '#141218'] },
      白金: { chip: '#d4ad64', main: ['#ebe6ea', '#c79f54'], sub: ['#201c28', '#d8b26a'], shirt: ['#201d28', '#d8b26a'], accent: ['#6b1a34', '#c9a05d'], lining: ['#483a62', '#bdb0dc'], leather: ['#24202c', '#cfa862'], metal: ['#d8b26a', '#fff0c4'], satin: ['#2b2c72', '#a8b4ff'], sole: ['#231f2a', '#231f2a'] },
      深紅: { chip: '#e0be7c', main: ['#4a1526', '#dab468'], sub: ['#ece6e2', '#c8a15d'], shirt: ['#1b1720', '#dab468'], accent: ['#1d1824', '#c79f58'], lining: ['#382848', '#b6a4d2'], leather: ['#19161d', '#cfa862'], metal: ['#deb972', '#fff2cc'], satin: ['#352b76', '#b8b2ff'], sole: ['#151218', '#151218'] },
    },
  },
};
// 色見本（ボタンに出す色）: 表地と、差し色
export const chip = (c) => [c.main[0], c.chip || (c.satin || c.sub || c.accent || c.main)[0]];
const rgb = (h) => { const n = parseInt(h.slice(1), 16); return new THREE.Vector3((n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255); };
// 影の色: 濃い布は深く青紫へ、淡い布は浅く
const shade = (c) => { const l = c.x * .3 + c.y * .59 + c.z * .11, k = THREE.MathUtils.smoothstep(l, .12, .8); return new THREE.Vector3(.64 + .20 * k, .61 + .19 * k, .74 + .14 * k); };
export function paint(mat, set = {}, look = {}, skinShade = [.88, .81, .82]) { const P = { ...BASE, ...set }, u = mat.uniforms; u.uPal.value = ROLES.map((r) => rgb(P[r][0])); u.uPat.value = ROLES.map((r) => rgb(P[r][1])); u.uPsh.value = ROLES.map((r) => r === 'skin' ? new THREE.Vector3(...skinShade) : shade(rgb(P[r][0])));          // 腕と脚の影は、手と同じ色（礼装のみ血色寄りの影）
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
  dye(n, color) { const c = FITS[n].colors, f = this.got[n]; if (f && c) paint(f.mat, c[color] || Object.values(c)[0], FITS[n].look, FITS[n].skinShade); }
}
