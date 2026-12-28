import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toon, outline, eyeState } from './toon.js';

const TEX = { SU_Skin: 'face', SU_Ear: 'ear', SU_Eyes: 'eyes_over', SU_Hair: 'hair', SU_HairPlate: 'dome', SU_Cloth: 'cloth', SU_ClothB: 'body', SU_Lining: 'lining', SU_Pants: 'pants', SU_Boot: 'boot', SU_Shirt: 'shirt', SU_Cape: 'cape', SU_Gold: null };
export async function loadModel(base, info, texDir = 'tex') {
  const T = new THREE.TextureLoader(), have = new Set(info.tex);
  const get = async (n) => { if (!n || !have.has(n)) return null; const t = await T.loadAsync(`${base}${texDir}/${n}.webp${info.mark ? '?v=' + info.mark : ''}`); t.flipY = false; return t; };
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`${base}suiren.glb${info.mark ? '?v=' + info.mark : ''}`), root = gltf.scene, cache = {}, morphs = [], lines = [];
  const names = new Set(); root.traverse((o) => { if (o.isMesh) names.add(o.material.name); });
  const lift = await get('face_lift'), under = await get('eyes_under');
  await Promise.all([...names].map(async (n) => { cache[n] = toon(n, await get(TEX[n]), n === 'SU_Skin' ? lift : n === 'SU_Eyes' ? under : null); }));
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
  // いつもの顔は口を閉じる。口を動かす表情では、その分だけ戻す
  const MOUTH = ['O', 'Grin', 'U', 'E', 'I', 'JawOpen', 'Pout', 'A', 'Laugh', 'Frown', 'Smile'];
  // 目は表情では形を変えず、絵を入れ替える。顔の向きの補正（View…）だけは、まわりの肌と一緒に動かす
  const setFace = (q) => { const e = { ...q }, open = Math.min(1, MOUTH.reduce((s, k) => s + (q[k] || 0), 0)); e.Close = Math.max(q.Close || 0, 1 - open); eyeState(q); for (const m of morphs) for (const [k, i] of Object.entries(m.morphTargetDictionary)) m.morphTargetInfluences[i] = m.material !== cache.SU_Eyes || k.startsWith('View') ? e[k] || 0 : 0; Object.assign(face, e); };
  return { root, gltf, materials: cache, meshes, lines, morphs, setFace };
}
