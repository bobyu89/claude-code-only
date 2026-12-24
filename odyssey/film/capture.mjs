// node capture.mjs WORK NODE_MODULES : renders WORK/sparks/job.json (pictures of one batch) in headless Chromium.
import { createRequire } from 'node:module'; import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url); let pw; try { pw = require('playwright'); } catch { pw = createRequire(process.execPath.replace(/bin\/node$/, 'lib/node_modules/'))('playwright'); }
const [work, nm] = process.argv.slice(2), here = path.dirname(fileURLToPath(import.meta.url)), job = JSON.parse(fs.readFileSync(path.join(work, 'sparks/job.json')));
const html = `<!doctype html><body style="margin:0;background:#000"><canvas id=c></canvas><script type=importmap>{"imports":{"three":"/nm/three/build/three.module.js"}}</script><script type=module>
import { createSparks } from '/sparks.js'; const shot = await (await fetch('/job.json')).json(), c = document.getElementById('c'), r = createSparks(shot, c);
window.grab = async (k) => { const p = shot.pictures[k]; if (p.file) p.depth = new Float32Array(await (await fetch('/depth/' + p.id)).arrayBuffer()); r(k); return c.toDataURL('image/png'); }; window.ready = true;</script>`;
const srv = http.createServer((q, r) => {
  const u = q.url.split('?')[0]; if (u === '/') { r.setHeader('content-type', 'text/html'); return r.end(html); }
  const f = u === '/job.json' ? path.join(work, 'sparks/job.json') : u.startsWith('/depth/') ? path.join(work, 'sparks', path.basename(u) + '.depth') : u.startsWith('/nm/') ? path.join(nm, path.normalize(u.slice(4))) : path.join(here, path.normalize(u));
  if (!fs.existsSync(f)) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', f.endsWith('.js') ? 'text/javascript' : 'application/octet-stream'); fs.createReadStream(f).pipe(r);
}).listen(0, '127.0.0.1');
await new Promise((k) => srv.once('listening', k));
const b = await pw.chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage();
p.on('pageerror', (x) => console.error('page error', x.message)); p.on('console', (m) => m.type() === 'error' && console.error(m.text()));
await p.goto(`http://127.0.0.1:${srv.address().port}/`); await p.waitForFunction('window.ready', null, { timeout: 30000 });
for (const [k, q] of job.pictures.entries()) fs.writeFileSync(path.join(work, 'sparks', q.id + '.png'), Buffer.from((await p.evaluate((n) => window.grab(n), k)).split(',')[1], 'base64'));
console.log(`SPARKS ${job.pictures.length}`); await b.close(); srv.close();
