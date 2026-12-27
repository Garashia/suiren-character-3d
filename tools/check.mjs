// 公開ページをスマホ幅と PC 幅で開き、操作とエラーを確かめる: node tools/check.mjs 出力先フォルダ
import http from 'node:http'; import { readFile, mkdir } from 'node:fs/promises'; import path from 'node:path'; import { fileURLToPath } from 'node:url'; import { createRequire } from 'node:module';
const { chromium, devices } = createRequire(import.meta.url)('playwright'), D = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../docs'), out = path.resolve(process.argv[2] || 'work/check'); await mkdir(out, { recursive: true });
const T = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png', '.glb': 'model/gltf-binary' };
const srv = http.createServer(async (q, r) => { let p = decodeURIComponent(new URL(q.url, 'http://x').pathname).replace(/^\/suiren-character-3d/, ''); if (p.endsWith('/')) p += 'index.html'; try { const b = await readFile(path.join(D, p)); r.writeHead(200, { 'content-type': T[path.extname(p)] || 'application/octet-stream' }); r.end(b); } catch { r.writeHead(404); r.end(); } }).listen(0);
const base = `http://127.0.0.1:${srv.address().port}/suiren-character-3d/`, br = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); let bad = 0;
await Promise.all([['phone', { ...devices['Pixel 7'], deviceScaleFactor: 1 }], ['pc', { viewport: { width: 1280, height: 800 } }]].map(async ([n, o]) => {
  const c = await br.newContext(o), p = await c.newPage(), err = []; p.on('console', (m) => { if (m.type() === 'error' || /shader|WebGL.*(error|invalid)/i.test(m.text())) err.push(m.text().slice(0, 200)); }); p.on('pageerror', (e) => err.push(String(e))); p.on('response', (r) => { if (r.status() >= 400) err.push(r.status() + ' ' + r.url()); });
  await p.goto(base); await p.waitForSelector('body.ready', { timeout: 90000 }); await p.waitForTimeout(2500); await p.screenshot({ path: `${out}/${n}-1.png` });
  const over = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), small = await p.$$eval('button,a', (b) => b.filter((x) => x.getBoundingClientRect().height < 43).map((x) => x.textContent.trim()));
  const st = async () => p.evaluate(() => ({ pose: suiren.rig.cur, face: suiren.S.face, az: Math.round(Math.atan2(suiren.cam.position.x, suiren.cam.position.z) * 57.3) }));
  for (const k of ['Hip', 'Bow', 'Invite', 'Think', 'Wave', 'A', 'Stand']) { await p.click(`[data-pose=${k}]`); if ((await st()).pose !== k) err.push('pose ' + k); }
  // 表情ごとに、左右の目の絵が決まった番号（src/suiren/eyes.py の STATES の順）に替わるか。まばたきの間は別の番号になるので、そろうまで待つ
  for (const [k, r, l, d] of [['Joy', 4, 4, 0], ['Calm', 6, 6, 0], ['Wink', 0, 1, 0], ['Angry', 5, 5, 0], ['Sad', 3, 3, 0], ['Surprise', 2, 2, 0], ['Vacant', 6, 6, 1], ['Talk', 0, 0, 0], ['Smile', 0, 0, 0]]) {
    await p.click(`[data-face=${k}]`); if ((await st()).face !== k) err.push('face ' + k);
    await p.waitForFunction(([r, l, d]) => { const u = suiren.m.materials.SU_Eyes.uniforms; return u.uEye.value.x === r && u.uEye.value.y === l && Math.abs(u.uDull.value - d) < .1; }, [r, l, d], { timeout: 12000 }).catch(() => err.push('目 ' + k));
    if (k === 'Vacant') await p.screenshot({ path: `${out}/${n}-3.png` });
  }
  await p.click('[data-view=back]'); await p.waitForTimeout(n === 'pc' ? 5000 : 4000); const a = await st(); if (Math.abs(a.az) < 90) err.push('view back ' + a.az); await p.click('[data-pose=Wave]'); await p.click('[data-view=bust]'); await p.waitForTimeout(6000); await p.screenshot({ path: `${out}/${n}-2.png` });
  console.log(n, 'はみ出し', over, '小さいボタン', small, 'エラー', err); bad += err.length + (over > 0);
})); await br.close(); srv.close(); process.exit(bad ? 1 : 0);
