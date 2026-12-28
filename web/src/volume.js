// 顔と髪に立体感を出す。頭の丸みに沿った陰影の光と、髪が顔に落とす影のための「髪だけの奥行きの絵」を、毎回の描画の前に用意する
import * as THREE from 'three';
import { light } from './toon.js';

const A = new THREE.Vector3(-.54, .58, .61).normalize(), K = new THREE.Vector3(), R = new THREE.Vector3(), U = new THREE.Vector3(), F = new THREE.Vector3(), C = new THREE.Vector3(), P = new THREE.Vector3(), sz = new THREE.Vector2();
export class Volume {
  constructor(renderer, scene, model, rig, scale = 1) {
    Object.assign(this, { renderer, scene, scale, model, head: rig?.b.Head.o, rest: new THREE.Matrix4() }); if (this.head) this.rest.copy(rig.b.Head.o.matrixWorld);
    this.hair = [...model.meshes].filter((o) => /^SU_Hair(Plate)?$/.test(o.material.name));
    this.rt = new THREE.WebGLRenderTarget(4, 4, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false }); light.uHairD.value = this.rt.texture;
  }
  // 光は、体に対して決まった向きと、見る人の左上からの向きの中間に置く。どこから見ても明るい側と暗い側ができる
  render(cam) {
    const { renderer, scene, rt } = this; scene.updateMatrixWorld(); cam.updateMatrixWorld();
    cam.matrixWorld.extractBasis(R, U, F); K.copy(R).multiplyScalar(A.x).addScaledVector(U, A.y).addScaledVector(F, A.z).lerp(A, .55).normalize(); light.uKey.value.copy(K); light.uBack.value.copy(R).multiplyScalar(.70).addScaledVector(U, .50).addScaledVector(F, -.50).normalize();
    if (this.head) light.uHead.value.copy(this.head.matrixWorld).multiply(light.uHeadInv.value.copy(this.rest).invert()); light.uHeadInv.value.copy(light.uHead.value).invert();
    C.set(0, 1.63, 0).applyMatrix4(light.uHead.value); light.uMid.value = P.copy(C).sub(cam.position).dot(F) * -1; light.uFwd.value.copy(F).negate();
    renderer.getDrawingBufferSize(sz); const w = Math.max(4, Math.round(sz.x * this.scale)), h = Math.max(4, Math.round(sz.y * this.scale)); if (rt.width !== w || rt.height !== h) rt.setSize(w, h);
    light.uRes.value.set(1 / sz.x, 1 / sz.y); light.uKeyS.value.set(K.dot(R), K.dot(U));
    // 1 m が画面の何割になるか（頭の位置で）
    const f = cam.projectionMatrix.elements, d = cam.isOrthographicCamera ? 1 : Math.max(.05, light.uMid.value); light.uUv.value.set(f[0] / d / 2, f[5] / d / 2);
    const all = [...this.model.meshes, ...this.model.lines], vis = all.map((o) => o.visible), bg = scene.background, others = scene.children.filter((o) => o.isMesh).map((o) => [o, o.visible]);
    for (const o of all) o.visible = o.visible && this.hair.includes(o); others.forEach(([o]) => { o.visible = false; }); scene.background = null; light.uPass.value = 1;
    const cc = renderer.getClearColor(new THREE.Color()), ca = renderer.getClearAlpha(); renderer.setRenderTarget(rt); renderer.setClearColor(0xffffff, 1); renderer.clear(); renderer.render(scene, cam); renderer.setRenderTarget(null); renderer.setClearColor(cc, ca);
    light.uPass.value = 0; scene.background = bg; all.forEach((o, i) => { o.visible = vis[i]; }); others.forEach(([o, v]) => { o.visible = v; });
    renderer.render(scene, cam);
  }
}
