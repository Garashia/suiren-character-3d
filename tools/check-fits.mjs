// 公開ページの服装を、スマホ幅と PC 幅で確かめる: node tools/check-fits.mjs 出力先フォルダ [phone か pc。省くと両方]
// 全部の服と色を押す / 続けて押すと最後の服になる / 読み込めない時は前の服のまま知らせる / 軍服へ戻せる / 服と色を付けた URL で開ける
import http from 'node:http'; import { readFile, mkdir } from 'node:fs/promises'; import path from 'node:path'; import { fileURLToPath } from 'node:url'; import { createRequire } from 'node:module';
const { chromium, devices } = createRequire(import.meta.url)('playwright'), D = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../docs'), out = path.resolve(process.argv[2] || 'work/check'); await mkdir(out, { recursive: true });
const T = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png', '.glb': 'model/gltf-binary' };
const srv = http.createServer(async (q, r) => { let p = decodeURIComponent(new URL(q.url, 'http://x').pathname).replace(/^\/suiren-character-3d/, ''); if (p.endsWith('/')) p += 'index.html'; try { const b = await readFile(path.join(D, p)); r.writeHead(200, { 'content-type': T[path.extname(p)] || 'application/octet-stream' }); r.end(b); } catch { r.writeHead(404); r.end(); } }).listen(0);
const base = `http://127.0.0.1:${srv.address().port}/suiren-character-3d/`, br = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); let bad = 0;
await Promise.all([['phone', { ...devices['Pixel 7'], deviceScaleFactor: 1 }], ['pc', { viewport: { width: 1280, height: 800 } }]].filter(([n]) => !process.argv[3] || n === process.argv[3]).map(async ([n, o]) => {
  const c = await br.newContext(o), err = [], ng = []; let quiet = false;
  const open = async (u) => { const p = await c.newPage(); p.on('console', (m) => { if (!quiet && (m.type() === 'error' || /shader|WebGL.*(error|invalid)/i.test(m.text()))) err.push(m.text().slice(0, 200)); }); p.on('pageerror', (e) => err.push(String(e))); await p.goto(base + u); await p.waitForSelector('body.ready', { timeout: 90000 }); return p; };
  const p = await open(''), on = (q) => p.$$eval(q, (b) => b.filter((x) => x.getAttribute('aria-pressed') === 'true').map((x) => x.dataset.fit || x.dataset.color)), st = () => p.evaluate(() => { const { closet: k, m } = suiren, own = k.own.filter((o) => o.visible).length, fit = []; m.root.traverse((o) => { if (o.name.startsWith('Fit_') && o.visible) fit.push(o.name.split('_')[1]); }); return { now: k.now, own, fit: [...new Set(fit)], over: document.documentElement.scrollWidth - innerWidth }; });
  const worn = (f) => p.waitForFunction((f) => suiren.closet.now === f, f, { timeout: 30000 }).then(() => true, () => false);
  const fits = await p.$$eval('[data-fit]', (b) => b.map((x) => x.dataset.fit)); if (fits.length < 4) ng.push('服のボタンが ' + fits.length); let cols = 0;
  for (const f of fits.slice(1)) {
    await p.click(`[data-fit=${f}]`); if (!await worn(f)) { ng.push(f + ' に替わらない'); continue; }
    const s = await st(); if (s.own || s.fit.length !== 1 || s.fit[0] !== f) ng.push(`${f} 見えている服 ${JSON.stringify(s)}`); if (s.over > 0) ng.push(`${f} はみ出し ${s.over}`); if ((await on('[data-fit]')).join() !== f) ng.push(f + ' のボタンの印');
    const small = await p.$$eval('button,a', (b) => b.filter((x) => { const r = x.getBoundingClientRect(); return r.width && (r.height < 43 || r.width < 40); }).map((x) => x.textContent.trim() || x.getAttribute('aria-label'))); if (small.length) ng.push(`${f} 小さいボタン ${small}`);
    const seen = new Set(); for (const k of await p.$$eval('[data-color]', (b) => b.map((x) => x.dataset.color))) { await p.evaluate((k) => document.querySelector(`[data-color="${k}"]`).click(), k); cols++; seen.add(await p.evaluate(() => { const g = suiren.closet; return JSON.stringify(g.got[g.now].mat.uniforms.uPal.value.map((v) => v.toArray().map((q) => +q.toFixed(3)))); })); if ((await on('[data-color]')).join() !== k) ng.push(`${f} 色 ${k} の印`); }
    const nc = await p.$$eval('[data-color]', (b) => b.length); if (seen.size !== nc || nc < 3) ng.push(`${f} の色が ${seen.size}/${nc} 通り`);
  }
  // 続けて押す: 最後に押した服になる
  await p.evaluate(() => { for (const k of ['suit', 'swim', 'tails']) document.querySelector(`[data-fit=${k}]`).click(); }); await p.waitForTimeout(2500); let s = await st(); if (s.now !== 'tails' || s.fit.join() !== 'tails') ng.push('連打のあと ' + JSON.stringify(s));
  await p.click('[data-fit=uniform]'); await worn('uniform'); s = await st(); if (!s.own || s.fit.length) ng.push('軍服に戻らない ' + JSON.stringify(s)); if (await p.$$eval('[data-color]', (b) => b.filter((x) => x.offsetParent).length)) ng.push('軍服で色見本が残る'); await p.close();
  // 読み込めない時
  const q = await open('?fit=suit'); await q.waitForFunction(() => suiren.closet.now === 'suit', null, { timeout: 30000 }).catch(() => ng.push('?fit=suit で開けない')); quiet = true; await q.route('**/fit/swim*', (r) => r.abort()); await q.click('[data-fit=swim]'); await q.waitForFunction(() => document.body.innerText.includes('服を読み込めませんでした'), null, { timeout: 15000 }).catch(() => ng.push('失敗の知らせが出ない'));
  if (await q.evaluate(() => suiren.closet.now) !== 'suit') ng.push('失敗で服が変わった'); await q.unroute('**/fit/swim*'); quiet = false; await q.click('[data-fit=swim]'); await q.waitForFunction(() => suiren.closet.now === 'swim', null, { timeout: 30000 }).catch(() => ng.push('失敗のあと、もう一度選べない')); await q.waitForTimeout(1500); await q.screenshot({ path: `${out}/${n}-fit.png` });
  console.log(n, '服', fits.length, '色', cols, '不具合', ng, 'エラー', err); bad += ng.length + err.length;
})); await br.close(); srv.close(); process.exit(bad ? 1 : 0);
