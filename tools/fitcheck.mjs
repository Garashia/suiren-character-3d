// 私服の突き抜けを数える: node tools/fitcheck.mjs [服の名前...]
// 布の役（表地・シャツ・裏地…）ごとに塗り分けて、6 つの姿勢を 8 方向から撮る。
// --inject を付けると、裏地とシャツを 5 mm ふくらませて、わざと突き抜けさせる（数え方が働いているかの確認用）
// ボタンや留め具は数えない。別の布に囲まれた小さな島は、下の布が上の布を突き抜けて見えている所とみなす
import { createServer } from 'node:http'; import { readFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs'; import { join, dirname, extname } from 'node:path'; import { fileURLToPath } from 'node:url'; import { createRequire } from 'node:module';
const root = join(dirname(fileURLToPath(import.meta.url)), '..'), { chromium } = createRequire('/')('playwright'), esbuild = createRequire(join(root, 'web/x.js'))('esbuild'), inject = process.argv.includes('--inject'), names = process.argv.slice(2).filter((n) => n[0] !== '-');
mkdirSync(join(root, 'work/fitcheck'), { recursive: true }); const js = join(root, `work/fitcheck/shot-${process.pid}.js`);
await esbuild.build({ entryPoints: [join(root, 'web/src/shot.js')], bundle: true, format: 'esm', outfile: js, nodePaths: [join(root, 'web/node_modules')], logLevel: 'error' });
const mime = { '.js': 'text/javascript', '.json': 'application/json', '.webp': 'image/webp', '.glb': 'model/gltf-binary' };
const srv = createServer((q, r) => { const u = q.url.split('?')[0]; if (u === '/') { r.setHeader('content-type', 'text/html'); return r.end('<!doctype html><body><script type="module" src="/shot.js"></script>'); } const f = u === '/shot.js' ? js : join(root, 'work', u); if (!existsSync(f)) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', mime[extname(f)] || 'application/octet-stream'); r.end(readFileSync(f)); }).listen(0);
const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }), p = await b.newPage(); p.on('pageerror', (e) => console.error('PAGE', e.message));
await p.goto(`http://localhost:${srv.address().port}/?flat`); await p.waitForFunction(() => window.ready); await p.evaluate(() => window.ready); let bad = 0;
for (const fit of names.length ? names : await p.evaluate(() => Object.keys(window.FITS).filter((n) => n !== 'uniform'))) {
  const res = await p.evaluate(async ([fit, inject]) => {
    await window.wear(fit); const lin = (c) => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4, tab = [...Array(10)].map((_, i) => Math.round(lin((i + .5) / 16) * 255)), role = (R) => { const i = tab.indexOf(R); return i < 0 ? -2 : i; };        // 役の番号は、GLB の中では線形の色になっている
    if (inject) for (const o of window.closet.got[fit].all.slice(0, 1)) { const { position: P, normal: N, color: C } = o.geometry.attributes; for (let i = 0; i < P.count; i++) { const k = role(Math.round(C.getX(i) * 255)); if (k === 4 || k === 2) P.setXYZ(i, P.getX(i) + N.getX(i) * (k === 4 ? -.005 : .005), P.getY(i) + N.getY(i) * (k === 4 ? -.005 : .005), P.getZ(i) + N.getZ(i) * (k === 4 ? -.005 : .005)); } P.needsUpdate = true; } const T = window.THREE, out = []; const own = new Map();
    for (const o of window.model.meshes) { own.set(o, o.material); const f = o.name.startsWith('Fit_'); o.material = new T.MeshBasicMaterial(f ? { vertexColors: true } : { color: 0x0000ff, side: T.DoubleSide }); }
    const cv = document.createElement('canvas'), w = cv.width = 440, h = cv.height = 800, g = cv.getContext('2d', { willReadFrequently: true });
    for (const pose of ['Stand', 'Hip', 'Bow', 'Invite', 'Think', 'Wave']) for (let az = 0; az < 360; az += 45) {
      window.shot({ w, h, az: az > 180 ? az - 360 : az, scale: 1.72, target: [0, .84, 0], fov: 14, pose, outline: false }); g.drawImage(document.querySelector('canvas'), 0, 0); const d = g.getImageData(0, 0, w, h).data, L = new Int16Array(w * h);
      for (let i = 0; i < L.length; i++) { const R = d[i * 4], B = d[i * 4 + 2]; L[i] = R > 250 && B > 250 ? -1 : B > 200 && R < 30 ? 99 : B < 6 ? role(R) : -2; }
      const seen = new Uint8Array(w * h), q = new Int32Array(w * h);
      for (let i = 0; i < L.length; i++) {
        if (seen[i] || L[i] < 0 || L[i] === 99) continue; let a = 0, z = 0; q[z++] = i; seen[i] = 1; const near = {}; let edge = 0;
        while (a < z) { const c = q[a++], x = c % w; for (const n of [x ? c - 1 : -1, x < w - 1 ? c + 1 : -1, c - w, c + w]) { if (n < 0 || n >= L.length) continue; if (L[n] === L[i]) { if (!seen[n]) { seen[n] = 1; q[z++] = n; } } else { near[L[n]] = (near[L[n]] || 0) + 1; edge++; } } }
        const [k, v] = Object.entries(near).sort((s, t) => t[1] - s[1])[0] || [-1, 0]; if ([1, 2, 4].includes(L[i]) && ![3, 5, 6].includes(+k) && z >= 3 && z < 60 && k >= 0 && k < 90 && v / edge > .95) out.push([pose, az, L[i], +k, z, i % w, Math.floor(i / w)]);
      }
    }
    for (const [o, mt] of own) o.material = mt; return out;
  }, [fit, inject]);
  const by = {}; for (const [, , a, k, z] of res) { const n = `${a}→${k}`; by[n] = by[n] || [0, 0]; by[n][0]++; by[n][1] += z; } writeFileSync(join(root, `work/fitcheck/${fit}.json`), JSON.stringify(res));
  console.log(fit, '小さな島', res.length, '画素', res.reduce((s, r) => s + r[4], 0), JSON.stringify(by)); bad += res.length;
}
await b.close(); srv.close();
