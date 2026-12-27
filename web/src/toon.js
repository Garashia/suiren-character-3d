// アニメ調の塗りと輪郭線。色は画面の色（sRGB）のまま計算する。設定画から採った色が、そのまま出るようにするため
import * as THREE from 'three';

export const light = { uGaze: { value: new THREE.Vector2() }, uLight: { value: new THREE.Vector3(-0.35, 0.62, 0.70).normalize() }, uPix: { value: 0.001 }, uLine: { value: 1 }, uSun: { value: new THREE.Color(1, 1, 1) }, uAmb: { value: new THREE.Color(1, 1, 1) } };

// 材質ごとの設定。shade: 影に掛ける色、thr/soft: 影の境目、line: 輪郭線 (mm) と色、hl: 光沢
const D = { color: [1, 1, 1], shade: [.80, .76, .84], thr: .02, soft: .16, rim: 0, spec: 0, specP: 40, line: .9, lineC: '#2b2733', double: false, lift: 0 };
export const STYLE = {
  SU_Skin: { shade: [.88, .81, .82], thr: -.18, soft: .22, line: .9, lineC: '#4a363c', liftTex: true },
  SU_SkinBody: { shade: [.88, .81, .82], thr: -.08, soft: .22, line: .8, lineC: '#4a363c' },
  SU_Nail: { shade: [.9, .8, .8], line: 0 },
  SU_LidWall: { shade: [1, 1, 1], line: 0, double: true }, SU_Lash: { shade: [1, 1, 1], line: 0, double: true }, SU_Brow: { shade: [1, 1, 1], line: 0, double: true },
  SU_Eye: { shade: [1, 1, 1], line: 0 }, SU_Iris: { shade: [1, 1, 1], line: 0 }, SU_Mouth: { shade: [1, 1, 1], line: 0, double: true },
  SU_Ear: { shade: [.88, .81, .82], thr: -.18, soft: .22, line: .7, lineC: '#4a363c' },
  SU_Hair: { shade: [.93, .92, .96], thr: -.12, soft: .14, line: .45, lineC: '#4d4657', cut: true, double: true },
  SU_HairPlate: { shade: [.90, .89, .94], thr: -.10, soft: .14, line: .5, lineC: '#4d4657', cut: true, double: true },
  SU_HairCap: { shade: [.8, .78, .86], line: 0, double: true },
  SU_Cloth: { shade: [.80, .78, .84], thr: -.15, soft: .10, line: .9, lineC: '#1d1a20', rim: .05 },
  SU_ClothB: { shade: [.80, .78, .84], thr: -.15, soft: .10, line: .9, lineC: '#1d1a20', rim: .05 },
  SU_Coat: { shade: [.70, .68, .78], thr: -.05, soft: .22, line: 1.0, lineC: '#15131b', rim: .10 },
  SU_Lining: { shade: [.78, .74, .78], thr: 0, soft: .25, line: .8, lineC: '#3a3138', double: true },
  SU_Pants: { shade: [.72, .70, .80], thr: -.05, soft: .25, line: 1.0, lineC: '#121017', rim: .08 },
  SU_Boot: { shade: [.70, .68, .78], thr: 0, soft: .2, line: 1.0, lineC: '#0e0c13', rim: .14, spec: .30, specP: 24 },
  SU_Shirt: { shade: [.84, .80, .84], thr: .0, soft: .2, line: .8, lineC: '#54464a' },
  SU_Gold: { shade: [.70, .60, .56], thr: .10, soft: .16, spec: .16, specP: 14, line: .6, lineC: '#4a3222' },
  SU_Gem: { shade: [.6, .6, .8], thr: .2, soft: .2, line: .5, lineC: '#1a1530', spec: .9, specP: 30 },
  SU_Cape: { shade: [.72, .68, .80], thr: -.05, soft: .25, line: .9, lineC: '#15131b', double: true, rim: .10 },
};

const VERT = /* glsl */`
#include <common>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
varying vec2 vUv0; varying vec3 vN, vP, vC, vT; varying float vA;
#ifdef OUTLINE
uniform float uW, uPix, uLine;
#endif
#ifdef GAZE
uniform vec2 uGaze;
#endif
vec3 toS(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
void main() {
  vUv0 = uv; vC = vec3(1.0); vA = 1.0;
  #if defined(USE_COLOR_ALPHA)
  vC = toS(color.rgb); vA = color.a;
  #elif defined(USE_COLOR)
  vC = toS(color);
  #endif
  #include <beginnormal_vertex>
  #include <morphinstance_vertex>
  #include <morphnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #ifdef GAZE
  transformed.xy += uGaze; transformed.z -= 0.45 * uGaze.x * sign(position.x);
  #endif
  #include <skinning_vertex>
  vN = normalize(mat3(modelMatrix) * objectNormal);
  vec4 w = modelMatrix * vec4(transformed, 1.0);
  #ifdef OUTLINE
  float dist = isOrthographic ? 1.0 : max(length(cameraPosition - w.xyz), 0.05);
  w.xyz += vN * min(uW, uPix * dist * 2.6) * uLine * vA;
  #endif
  vP = w.xyz; vec4 mvPosition = viewMatrix * w; gl_Position = projectionMatrix * mvPosition;
  #ifdef OUTLINE
  gl_Position.z += 0.00002 * gl_Position.w;
  #endif
}`;

const FRAG = /* glsl */`
uniform vec3 uColor, uShade, uLight, uSun, uAmb; uniform float uThr, uSoft, uRim, uSpec, uSpecP;
varying vec2 vUv0; varying vec3 vN, vP, vC; varying float vA;
#ifdef HAS_MAP
uniform sampler2D map;
#endif
#ifdef HAS_LIFT
uniform sampler2D uLift;
#endif
void main() {
  vec3 N = normalize(vN) * (gl_FrontFacing ? 1.0 : -1.0), V = normalize(cameraPosition - vP);
  vec4 t = vec4(uColor, 1.0);
  #ifdef HAS_MAP
  t *= texture2D(map, vUv0);
  #endif
  #ifdef CUT
  if (t.a < 0.5) discard;
  #endif
  vec3 c = t.rgb * vC;
  float nl = dot(N, uLight);
  #ifdef HAS_LIFT
  nl += texture2D(uLift, vUv0).r * 0.62;
  #endif
  float lit = smoothstep(uThr - uSoft, uThr + uSoft, nl);
  c *= mix(uShade, vec3(1.0), lit);
  vec3 H = normalize(uLight + V);
  c += uSpec * smoothstep(0.35, 0.75, pow(max(dot(N, H), 0.0), uSpecP)) * (0.35 + 0.65 * c);
  c += uRim * smoothstep(0.55, 0.95, 1.0 - abs(dot(N, V))) * vec3(0.75, 0.72, 0.9);
  c *= mix(uAmb, uSun, lit);
  gl_FragColor = vec4(c, 1.0);
}`;
const FRAG_LINE = /* glsl */`uniform vec3 uCol; varying float vA; varying vec2 vUv0; uniform sampler2D map; void main() { if (vA < 0.02) discard;
#ifdef CUT
 if (texture2D(map, vUv0).a < 0.5) discard;
#endif
 gl_FragColor = vec4(uCol, 1.0); }`;

export function toon(name, map, lift) {
  const s = { ...D, ...(STYLE[name] || {}) }, defines = {};
  if (map) { map.colorSpace = THREE.NoColorSpace; map.anisotropy = 8; map.needsUpdate = true; defines.HAS_MAP = ''; }
  if (lift) { lift.colorSpace = THREE.NoColorSpace; lift.needsUpdate = true; defines.HAS_LIFT = ''; }
  if (s.cut) defines.CUT = '';
  if (name === 'SU_Iris') defines.GAZE = '';
  const m = new THREE.ShaderMaterial({ name, vertexShader: VERT, fragmentShader: FRAG, defines, side: s.double ? THREE.DoubleSide : THREE.FrontSide, vertexColors: true,
    uniforms: { ...light, uColor: { value: new THREE.Vector3(...s.color) }, uShade: { value: new THREE.Vector3(...s.shade) }, uThr: { value: s.thr }, uSoft: { value: s.soft }, uRim: { value: s.rim }, uSpec: { value: s.spec }, uSpecP: { value: s.specP }, map: { value: map || null }, uLift: { value: lift || null } } });
  m.userData.style = s; return m;
}
export function outline(name, map) {
  const s = { ...D, ...(STYLE[name] || {}) }; if (!s.line) return null;
  const c = new THREE.Color(s.lineC).convertLinearToSRGB();
  return new THREE.ShaderMaterial({ name: name + '_line', vertexShader: VERT, fragmentShader: FRAG_LINE, defines: s.cut ? { OUTLINE: '', CUT: '' } : { OUTLINE: '' }, side: THREE.BackSide, vertexColors: true,
    uniforms: { uW: { value: s.line * .001 }, uPix: light.uPix, uLine: light.uLine, map: { value: map || null }, uCol: { value: new THREE.Vector3(c.r, c.g, c.b) } } });
}
