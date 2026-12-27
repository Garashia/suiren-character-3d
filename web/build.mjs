// 公開ページを docs/ に組み立てる。先に python src/build.py と npm install を済ませておく
import { build } from 'esbuild';
import { cp, mkdir, rm, writeFile, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { prune, quantize, reorder } from '@gltf-transform/functions';
import { MeshoptEncoder } from 'meshoptimizer';
const R = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), D = path.join(R, 'docs'), M = path.join(R, 'work/model');
await build({ entryPoints: [path.join(R, 'web/src/app.js')], bundle: true, minify: true, format: 'esm', target: 'es2021', outfile: path.join(D, 'app.js'), legalComments: 'none' });
await cp(path.join(R, 'web/public'), D, { recursive: true });
await mkdir(path.join(D, 'download'), { recursive: true }); await cp(path.join(R, 'work/release/Suiren.glb'), path.join(D, 'download/Suiren.glb')); const gb = Math.round((await stat(path.join(D, 'download/Suiren.glb'))).size / 1e6), ih = path.join(D, 'index.html'); await writeFile(ih, (await readFile(ih, 'utf8')).replace('@@GLB@@', gb));
await rm(path.join(D, 'model'), { recursive: true, force: true }); await mkdir(path.join(D, 'model'), { recursive: true });
await MeshoptEncoder.ready; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(path.join(M, 'suiren.glb')); await doc.transform(prune({ keepAttributes: true }), reorder({ encoder: MeshoptEncoder }), quantize({ pattern: /^(NORMAL|TEXCOORD|COLOR|JOINTS|WEIGHTS)(_\d+)?$/, quantizeTexcoord: 14, quantizeNormal: 10, quantizeColor: 8, quantizeWeight: 8 }));
doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.QUANTIZE }); await io.write(path.join(D, 'model/suiren.glb'), doc);
const info = JSON.parse(await readFile(path.join(M, 'info.json'))); for (const s of ['tex', 'tex-s']) for (const n of info.tex) await cp(path.join(M, s, n + '.webp'), path.join(D, 'model', s, n + '.webp'));
await writeFile(path.join(D, 'model/info.json'), JSON.stringify(info)); console.log('glb', ((await stat(path.join(D, 'model/suiren.glb'))).size / 1e6).toFixed(2), 'MB');
