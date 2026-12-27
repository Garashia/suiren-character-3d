import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toon, outline } from './toon.js';

const TEX = { SU_Skin: 'face', SU_Ear: 'ear', SU_Iris: 'iris', SU_Hair: 'hair', SU_HairPlate: 'dome', SU_HairView: 'hairview', SU_Cloth: 'cloth', SU_ClothB: 'body', SU_Lining: 'lining', SU_Pants: 'pants', SU_Boot: 'boot', SU_Shirt: 'shirt', SU_Cape: 'cape', SU_Gold: null };
const REST = .42;
export async function loadModel(base, info, texDir = 'tex') {
  const T = new THREE.TextureLoader(), have = new Set(info.tex);
  const get = async (n) => { if (!n || !have.has(n)) return null; const t = await T.loadAsync(`${base}${texDir}/${n}.webp${info.mark ? '?v=' + info.mark : ''}`); t.flipY = false; return t; };
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`${base}suiren.glb${info.mark ? '?v=' + info.mark : ''}`), root = gltf.scene, cache = {}, morphs = [], lines = [];
  const names = new Set(); root.traverse((o) => { if (o.isMesh) names.add(o.material.name); });
  const lift = await get('face_lift');
  await Promise.all([...names].map(async (n) => { cache[n] = toon(n, await get(TEX[n]), n === 'SU_Skin' ? lift : null); }));
  const meshes = []; root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const o of meshes) {
    const n = o.material.name; o.material = cache[n]; o.frustumCulled = false;
    if (o.morphTargetDictionary) morphs.push(o);
    const lm = outline(n, cache[n].uniforms.map.value); if (!lm) continue;
    const l = o.isSkinnedMesh ? new THREE.SkinnedMesh(o.geometry, lm) : new THREE.Mesh(o.geometry, lm);
    if (o.isSkinnedMesh) l.bind(o.skeleton, o.bindMatrix);
    if (o.morphTargetInfluences) { l.morphTargetInfluences = o.morphTargetInfluences; l.morphTargetDictionary = o.morphTargetDictionary; }
    l.name = o.name + '_line'; l.frustumCulled = false; l.renderOrder = -1; l.position.copy(o.position); l.quaternion.copy(o.quaternion); l.scale.copy(o.scale); o.parent.add(l); lines.push(l);
  }
  const face = {};
  // いつもの顔: 設定画に合わせて、まぶたを少し下げ、口を閉じる。口や目を大きく動かす表情では、その分だけ戻す
  const MOUTH = ['O', 'Grin', 'U', 'E', 'I', 'JawOpen', 'Pout', 'A', 'Laugh', 'Frown', 'Smile'];
  const setFace = (q) => { const e = { ...q }, open = Math.min(1, MOUTH.reduce((s, k) => s + (q[k] || 0), 0)), eye = Math.min(1, ['Wide', 'Blink', 'Blink_L', 'Blink_R', 'Joy', 'EyeAngry', 'EyeSad'].reduce((s, k) => s + (q[k] || 0), 0)); e.Close = Math.max(q.Close || 0, 1 - open); e.HalfLid = Math.max(q.HalfLid || 0, REST * (1 - eye)); for (const m of morphs) for (const [k, i] of Object.entries(m.morphTargetDictionary)) m.morphTargetInfluences[i] = e[k] || 0; Object.assign(face, e); };
  return { root, gltf, materials: cache, meshes, lines, morphs, setFace };
}
