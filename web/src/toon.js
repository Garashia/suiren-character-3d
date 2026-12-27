// アニメ調の塗りと輪郭線。色は画面の色（sRGB）のまま計算する。設定画から採った色が、そのまま出るようにするため
import * as THREE from 'three';

export const light = { uAz: { value: 0 }, uKey: { value: new THREE.Vector3(-.5, .6, .6).normalize() }, uKeyS: { value: new THREE.Vector2(-.5, .6) }, uHead: { value: new THREE.Matrix4() }, uHeadInv: { value: new THREE.Matrix4() }, uFwd: { value: new THREE.Vector3(0, 0, -1) }, uMid: { value: 1 }, uUv: { value: new THREE.Vector2(1, 1) }, uRes: { value: new THREE.Vector2(1, 1) }, uHairD: { value: null }, uPass: { value: 0 }, uVol: { value: 1 },
  locks: 0, uView: { value: new Array(16).fill(1) }, uGaze: { value: new THREE.Vector2() }, uEye: { value: new THREE.Vector2(0, 0) }, uDull: { value: 0 }, uLight: { value: new THREE.Vector3(-0.35, 0.62, 0.70).normalize() }, uPix: { value: 0.001 }, uLine: { value: 1 }, uSun: { value: new THREE.Color(1, 1, 1) }, uAmb: { value: new THREE.Color(1, 1, 1) } };

// 材質ごとの設定。shade: 影に掛ける色、thr/soft: 影の境目、line: 輪郭線 (mm) と色、hl: 光沢
const D = { color: [1, 1, 1], shade: [.80, .76, .84], thr: .02, soft: .16, rim: 0, spec: 0, specP: 40, line: .9, lineC: '#2b2733', double: false, lift: 0 };
export const STYLE = {
  SU_Skin: { shade: [.912, .852, .860], thr: -.18, soft: .22, line: .9, lineC: '#4a363c', liftTex: true, vol: 'FACE' },
  SU_SkinBody: { shade: [.88, .81, .82], thr: -.08, soft: .22, line: .8, lineC: '#4a363c' },
  SU_Nail: { shade: [.9, .8, .8], line: 0 },
  SU_LidWall: { shade: [1, 1, 1], line: 0, double: true }, SU_Lash: { shade: [1, 1, 1], line: 0, double: true }, SU_Brow: { shade: [1, 1, 1], line: 0, double: true },
  SU_Eyes: { line: 0 }, SU_Mouth: { shade: [1, 1, 1], line: 0, double: true },
  SU_Ear: { shade: [.912, .852, .860], thr: -.18, soft: .22, line: .7, lineC: '#4a363c', vol: 'FACE' },
  SU_Hair: { vol: 'HAIR', shade: [.93, .92, .96], thr: -.12, soft: .14, line: .45, lineC: '#4d4657', cut: true, lock: true, double: true },
  SU_HairPlate: { vol: 'HAIR', shade: [.90, .89, .94], thr: -.10, soft: .14, line: .5, lineC: '#4d4657', cut: true, double: true },
  SU_HairView: { vol: 'HAIR', shade: [.95, .94, .97], thr: -.12, soft: .14, line: 0, cut: true, lock: true, double: true },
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
#ifdef LOCK
attribute vec2 uv1; varying vec2 vLock;
#endif
#ifdef PLATE
uniform float uAz;
#endif
vec3 toS(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
void main() {
  #ifdef LOCK
  vLock = vec2(uv1.x * 16.0, uv1.y);
  #endif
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
  #include <skinning_vertex>
  vN = normalize(mat3(modelMatrix) * objectNormal);
  vec4 w = modelMatrix * vec4(transformed, 1.0);
  #ifdef OUTLINE
  float dist = isOrthographic ? 1.0 : max(length(cameraPosition - w.xyz), 0.05);
  w.xyz += vN * min(uW, uPix * dist * 2.6) * uLine * vA;
  #endif
  vP = w.xyz; vec4 mvPosition = viewMatrix * w; gl_Position = projectionMatrix * mvPosition;
  #ifdef SHEET
  { float ly = vLock.x < 9.0 ? 1.0 : vLock.x < 11.0 ? 2.0 : (vLock.x > 12.0 && vLock.x < 13.0) ? 4.0 : 3.0; vec4 q = projectionMatrix * (mvPosition + vec4(0.0, 0.0, ly * 0.004, 0.0)); gl_Position.z = q.z / q.w * gl_Position.w; }      // 次に出る絵ほど手前に置き、重なりのちらつきを防ぐ
  #endif
  #ifdef PLATE
  { float a = abs(uAz); vec4 q = projectionMatrix * (mvPosition - vec4(0.0, 0.0, a > 50.0 && a < 163.0 ? 0.024 : 0.0, 0.0)); gl_Position.z = q.z / q.w * gl_Position.w; }      // 真横では、首へ曲げた毛束の手前に下地の面が出ないようにする
  #endif
  #ifdef DEEP
  { vec4 q = projectionMatrix * (mvPosition - vec4(0.0, 0.0, 0.004, 0.0)); gl_Position.z = q.z / q.w * gl_Position.w; }      // 口の中は奥に置き、肌の裏にある袋のふちが頬へにじむのを防ぐ
  #endif
  #ifdef OUTLINE
  gl_Position.z += 0.00002 * gl_Position.w;
  #endif
}`;

// 毛束は、なぞった絵の向きから離れるほど薄くして、その向きの絵の束と入れ替える
const LOCK = `#ifdef LOCK
varying vec2 vLock; uniform float uView[16];
#endif`;
const LOCK_CUT = `
  float vw = 1.0;
  #ifdef LOCK
  vw = uView[int(vLock.x)]; if (vw < 0.02) discard;
  #endif
`;
const FRAG = /* glsl */`
uniform float uAz; uniform vec3 uColor, uShade, uLight, uSun, uAmb; uniform float uThr, uSoft, uRim, uSpec, uSpecP;
varying vec2 vUv0; varying vec3 vN, vP, vC; varying float vA;
#ifdef HAS_MAP
uniform sampler2D map;
#endif
#ifdef HAS_LIFT
uniform sampler2D uLift; const float uCheek = 0.16;
#endif
${LOCK}
#ifdef VOLUME
uniform vec3 uKey, uFwd; uniform vec2 uKeyS, uUv, uRes; uniform mat4 uHead, uHeadInv; uniform float uMid, uPass, uVol; uniform sampler2D uHairD;
const vec3 HC = vec3(0.0, 1.638, -0.007), HR = vec3(0.075, 0.102, 0.092);      // 頭を包む楕円体の中心と半径 (m)
float dep(vec3 p) { return (dot(p - cameraPosition, uFwd) - uMid) / 0.5 + 0.5; }
// 髪の奥行きの絵を引き、肌より手前に髪があるか（1 mm〜9 cm）を見る。o は画面上のずれ (m)
float cover(vec2 o, float d) { float h = texture2D(uHairD, gl_FragCoord.xy * uRes + o * uUv).r, g = (d - h) * 0.5; return step(0.001, g) * step(g, 0.09); }
#endif
void main() {
  ${LOCK_CUT}
  vec3 N = normalize(vN) * (gl_FrontFacing ? 1.0 : -1.0), V = normalize(cameraPosition - vP);
  #ifdef DEEP
  if (abs(dot(normalize(cross(dFdx(vP), dFdy(vP))), V)) < 0.10) discard;      // ほぼ真横を向いた面は、画素の端で奥行きが狂い、肌の手前へ出てしまう
  #endif
  vec4 t = vec4(uColor, 1.0);
  #ifdef HAS_MAP
  t *= texture2D(map, vUv0);
  #endif
  #ifdef PLATE
  { float pa = vUv0.x * 360.0 - 180.0; bool sv = abs(uAz) > 55.0 && abs(uAz) < 163.0, far = pa * uAz < 0.0 && abs(uAz) < 112.0; if (sv ? (!far && abs(pa) < 74.0) || (abs(uAz) > 112.0 && abs(pa) < 122.0 && 88.0 - 138.0 * vUv0.y < 24.0) : ((abs(pa) < 74.0 || (far && abs(uAz) > 14.0 && abs(pa) < 125.0)) && 88.0 - 138.0 * vUv0.y < 42.0)) discard; }       // 前髪は、向きごとの絵の面に任せる
  #endif
  #ifdef CUT
  float cov = clamp((t.a - 0.5) / max(fwidth(t.a), 0.001) + 0.5, 0.0, 1.0) * clamp(vw + (fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.24 * step(vw, 0.995), 0.0, 1.0); if (cov < 0.02) discard;
  #endif
  vec3 c = t.rgb * vC;
  #ifdef HAIR
  if (uPass > 0.5) { if (cov < 0.5) discard; gl_FragColor = vec4(vec3(clamp(dep(vP), 0.0, 0.99)), 1.0); return; }
  #endif
  float nl = dot(N, uLight);
  #ifdef HAS_LIFT
  vec3 sm = texture2D(uLift, vUv0).rgb; nl += sm.r * 0.62 * (1.0 - uVol);                       // 柔らかい頬のマップ（R 影をおさえる / G まるみ / B 影の境目の赤み）
  #endif
  #ifdef VOLUME
  // 面ごとの細かな向きではなく、頭の丸みに寄せた向きで塗る。面の乱れを拾わず、大きな丸みだけが見える
  vec3 q = (uHeadInv * vec4(vP, 1.0)).xyz, e = normalize(mat3(uHead) * ((q - HC) / (HR * HR)));
  #endif
  #ifdef FACE
  float onFace = smoothstep(1.525, 1.545, q.y + 0.35 * max(q.z, 0.0)); vec3 B = normalize(mix(N, e, 0.55 * onFace));
  nl = mix(nl, dot(B, uKey), uVol);
  float lit = mix(smoothstep(uThr - uSoft, uThr + uSoft, nl), smoothstep(-0.16, 0.38, nl), uVol), ao = 0.0;
  { float d = dep(vP), s = 0.0; vec2 k = uKeyS * 0.0115;                                   // 髪の影: 光の来る側へ少しずらした所に髪があれば影。丸みの影とは二重に掛けない
    for (int i = 0; i < 18; i++) { float t = float(i) * 2.39996; s += cover(k + vec2(cos(t), sin(t)) * 0.00068 * sqrt(float(i) + 0.5), d); }
    for (int i = 0; i < 14; i++) { float t = float(i) * 2.39996; ao += cover(vec2(cos(t), sin(t)) * 0.0038 * sqrt(float(i) + 0.5) + k * 0.4, d); }      // 髪の際の暗がり
    lit *= 1.0 - 0.85 * uVol * smoothstep(0.45, 0.95, s / 18.0); ao = uVol * smoothstep(0.25, 1.0, ao / 14.0); }      // 細い毛先は影を落とさない
  #else
  float lit = smoothstep(uThr - uSoft, uThr + uSoft, nl);
  #endif
  c *= mix(uShade, vec3(1.0), lit);
  #ifdef HAS_LIFT
  { float f = max(dot(N, V), 0.0), edge = 1.0 - smoothstep(0.10, 0.80, f), top = smoothstep(0.55, 1.0, f);
    c *= mix(vec3(1.0), vec3(1.0, 0.925, 0.915), sm.g * edge * 0.85); c += (1.0 - c) * sm.g * top * uCheek;
    c *= mix(vec3(1.0), vec3(1.015, 0.968, 0.958), 4.0 * lit * (1.0 - lit) * sm.b); }
  #endif
  #ifdef FACE
  c *= mix(vec3(1.0), vec3(0.965, 0.930, 0.935), ao);
  #endif
  #ifdef HAIR
  { float warm = smoothstep(-0.04, 0.05, t.r - t.b), h = dot(normalize(mix(N, e, 0.80)), uKey), under = smoothstep(1.612, 1.535, q.y), sheen = pow(max(dot(e, normalize(uKey + V * 0.9)), 0.0), 14.0);
    c *= mix(vec3(1.0), mix(mix(vec3(0.775, 0.750, 0.835), vec3(0.885, 0.850, 0.845), warm), vec3(1.0), smoothstep(-0.30, 0.55, h)), uVol); c *= mix(vec3(1.0), mix(vec3(0.90, 0.885, 0.93), vec3(0.94, 0.925, 0.925), warm), under * uVol); c += (1.0 - c) * sheen * 0.16 * uVol; }
  #endif
  vec3 H = normalize(uLight + V);
  c += uSpec * smoothstep(0.35, 0.75, pow(max(dot(N, H), 0.0), uSpecP)) * (0.35 + 0.65 * c);
  c += uRim * smoothstep(0.55, 0.95, 1.0 - abs(dot(N, V))) * vec3(0.75, 0.72, 0.9);
  c *= mix(uAmb, uSun, lit);
  #ifdef CUT
  gl_FragColor = vec4(c, cov);
  #else
  gl_FragColor = vec4(c, 1.0);
  #endif
}`;
const FRAG_LINE = /* glsl */`uniform vec3 uCol; varying float vA; varying vec2 vUv0; uniform sampler2D map; uniform float uAz;
${LOCK}
void main() { if (vA < 0.02) discard;
${LOCK_CUT}
if (vw < 0.6) discard;
#ifdef PLATE
 { float pa = vUv0.x * 360.0 - 180.0; bool sv = abs(uAz) > 55.0 && abs(uAz) < 163.0, far = pa * uAz < 0.0 && abs(uAz) < 112.0; if (sv ? (!far && abs(pa) < 74.0) || (abs(uAz) > 112.0 && abs(pa) < 122.0 && 88.0 - 138.0 * vUv0.y < 24.0) : ((abs(pa) < 74.0 || (far && abs(uAz) > 14.0 && abs(pa) < 125.0)) && 88.0 - 138.0 * vUv0.y < 42.0)) discard; }
#endif
#ifdef CUT
 if (texture2D(map, vUv0).a < 0.5) discard;
#endif
 gl_FragColor = vec4(uCol, 1.0); }`;

// 目: 設定画の目の絵（まつげと線、白目）の間に瞳をはさむ。uEye は左右の絵の番号。並びと寸法は src/suiren/eyes.py と同じ
const EYE = /* glsl */`
uniform sampler2D map, uLift; uniform vec2 uGaze, uEye; uniform float uDull; varying vec2 vUv0; varying vec3 vP;
uniform vec3 uFwd; uniform vec2 uKeyS, uUv, uRes; uniform float uMid, uVol; uniform sampler2D uHairD;
const vec2 MM = vec2(70.0, 52.5);
vec4 cell(sampler2D t, float i, vec2 q) { return texture2D(t, (vec2(mod(i, 4.0), floor(i / 4.0)) + q) / 4.0); }
void main() {
  float e = step(0.25, vUv0.x), i = 2.0 * (e < 0.5 ? uEye.x : uEye.y) + e; vec2 q = vUv0 * 4.0 - vec2(e, 0.0);
  vec4 o = cell(map, i, q), u = cell(uLift, i, q);
  vec2 d = (q * MM - vec2(e < 0.5 ? 39.0 : 31.0, 26.45) - vec2(uGaze.x, -uGaze.y) * 1000.0) / 10.6;
  vec2 iq = 0.5 + clamp(d, -1.02, 1.02) * 186.0 / vec2(512.0, 384.0); vec4 ir = mix(cell(map, 14.0 + e, iq), cell(uLift, 14.0 + e, iq), uDull);      // 虚ろな瞳は白目の絵の空いたます目にある
  ir.a *= step(max(abs(d.x), abs(d.y)), 1.0);
  float sh = 0.25 * (cell(map, i, q - vec2(0.0, 0.024)).a + cell(map, i, q - vec2(0.0, 0.032)).a + cell(map, i, q - vec2(0.006, 0.036)).a + cell(map, i, q - vec2(-0.006, 0.036)).a);
  float hd = (dot(vP - cameraPosition, uFwd) - uMid) / 0.5 + 0.5, hs = 0.0;
  for (int k = 0; k < 8; k++) { float a = float(k) * 2.39996, g = (hd - texture2D(uHairD, gl_FragCoord.xy * uRes + (uKeyS * 0.0115 + vec2(cos(a), sin(a)) * 0.0009 * sqrt(float(k) + 0.5)) * uUv).r) * 0.5; hs += step(0.001, g) * step(g, 0.09) / 8.0; }
  hs = smoothstep(0.45, 0.95, hs);
  vec3 c = mix(u.rgb * mix(vec3(1.0), vec3(0.86, 0.85, 0.90), 0.3 + 0.7 * hs * uVol), ir.rgb * (1.0 - 0.10 * hs * uVol), ir.a) * (1.0 - 0.30 * sh * vec3(1.0, 1.0, 0.8));
  gl_FragColor = vec4(o.rgb * o.a + c * u.a * (1.0 - o.a), o.a + u.a * (1.0 - o.a)); if (gl_FragColor.a < 0.004) discard;
}`;
// 表情の強さから、左右それぞれに出す目の絵を選ぶ。まばたきは 伏し目 → 閉じ目 → 伏し目 の順に入れ替わる
export function eyeState(q) {
  const v = (k) => q[k] || 0, one = (shut) => {
    if (shut > .6) return 1;
    const [w, i] = [[v('Wide'), 2], [v('EyeSad'), 3], [v('Joy'), 4], [v('EyeAngry'), 5]].sort((a, b) => b[0] - a[0])[0];
    if (shut > .22) return 6;
    if (w > .5) return i;
    if (i === 4 && w > .2) return 6;
    return Math.max(v('HalfLid'), v('Vacant')) > .6 ? 6 : 0;
  };
  light.uDull.value = Math.min(1, v('Vacant')); light.uEye.value.set(one(Math.max(v('Blink'), v('Blink_R'), v('Wink_R'))), one(Math.max(v('Blink'), v('Blink_L'), v('Wink_L'))));
}

export function toon(name, map, lift) {
  if (name === 'SU_Eyes') {
    for (const t of [map, lift]) { t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4; t.needsUpdate = true; }
    return new THREE.ShaderMaterial({ name, vertexShader: VERT, fragmentShader: EYE, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      uniforms: { map: { value: map }, uLift: { value: lift }, ...Object.fromEntries(['uGaze', 'uEye', 'uDull', 'uFwd', 'uKeyS', 'uUv', 'uRes', 'uMid', 'uVol', 'uHairD'].map((k) => [k, light[k]])) } });
  }
  const s = { ...D, ...(STYLE[name] || {}) }, defines = {};
  if (map) { map.colorSpace = THREE.NoColorSpace; map.anisotropy = 8; map.needsUpdate = true; defines.HAS_MAP = ''; }
  if (lift) { lift.colorSpace = THREE.NoColorSpace; lift.needsUpdate = true; defines.HAS_LIFT = ''; }
  if (s.vol) { defines.VOLUME = ''; defines[s.vol] = ''; } if (s.cut) defines.CUT = ''; if (s.lock) defines.LOCK = ''; if (name === 'SU_HairPlate') defines.PLATE = ''; if (name === 'SU_HairView') defines.SHEET = ''; if (name === 'SU_Mouth') defines.DEEP = '';
  const m = new THREE.ShaderMaterial({ name, vertexShader: VERT, fragmentShader: FRAG, defines, alphaToCoverage: !!s.cut, ...(s.cut && { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor, blendEquationAlpha: THREE.MaxEquation, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor }), side: s.double ? THREE.DoubleSide : THREE.FrontSide, vertexColors: true,
    uniforms: { ...Object.fromEntries(Object.entries(light).filter(([k]) => k[0] === 'u')), uColor: { value: new THREE.Vector3(...s.color) }, uShade: { value: new THREE.Vector3(...s.shade) }, uThr: { value: s.thr }, uSoft: { value: s.soft }, uRim: { value: s.rim }, uSpec: { value: s.spec }, uSpecP: { value: s.specP }, map: { value: map || null }, uLift: { value: lift || null } } });
  m.userData.style = s; return m;
}
// 見る角度（頭の正面から、本人の左が +。度）に合う絵の髪を出す。uView の番号は 8 正面, 9 右斜め, 10 左斜め, 11 右真横, 12 真後ろ, 13 左真横, 14 右後ろ, 15 左後ろ, 6 は隙間用の束。
// 新しい絵が出きってから前の絵を消す（両方が半分になると奥の顔が透ける）。dt を渡さなければ、すぐ切り替える
const norm = (az) => ((az + 540) % 360) - 180;
const pick = (az) => {
  const n = norm(az), a = Math.abs(n), left = n >= 0;
  if (a < 15) return 8;
  if (a < 57) return left ? 10 : 9;
  if (a < 112) return left ? 13 : 11;
  if (a < 160) return left ? 15 : 14;
  return 12;
};
let zone = 0;
const HW = new Array(16).fill(0);
HW[7] = 1;
light.uView.value = HW;
export function hairView(az, dt) {
  light.uAz.value = az; light.uView.value = HW;
  const now = dt === undefined, k = now ? 1 : dt / 0.16;
  // 境目で行ったり来たりしないよう、少し行き過ぎてから替える
  if (now || !zone || (pick(az - 2.5) !== zone && pick(az + 2.5) !== zone)) zone = pick(az);
  HW[zone] = Math.min(1, HW[zone] + k);
  if (HW[zone] >= 1) for (let i = 8; i < 16; i++) if (i !== zone) HW[i] = Math.max(0, HW[i] - k);
  const un = zone < 11 ? 1 : 0;
  HW[6] = un > HW[6] ? Math.min(1, HW[6] + k) : Math.max(un, HW[6] - k);
}
export function outline(name, map) {
  const s = { ...D, ...(STYLE[name] || {}) }; if (!s.line) return null;
  const c = new THREE.Color(s.lineC).convertLinearToSRGB();
  return new THREE.ShaderMaterial({ name: name + '_line', vertexShader: VERT, fragmentShader: FRAG_LINE, defines: { OUTLINE: '', ...(s.cut && { CUT: '' }), ...(s.lock && { LOCK: '' }), ...(name === 'SU_HairPlate' && { PLATE: '' }) }, side: THREE.BackSide, vertexColors: true,
    uniforms: { uW: { value: s.line * .001 }, uPix: light.uPix, uLine: light.uLine, uView: light.uView, uAz: light.uAz, map: { value: map || null }, uCol: { value: new THREE.Vector3(c.r, c.g, c.b) } } });
}
