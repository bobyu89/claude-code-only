// node capture.mjs WORKDIR START END STEP : renders the ember layer in headless Chromium.
import { createRequire } from 'node:module';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url); let pw; try { pw = require('playwright'); } catch { pw = createRequire(process.execPath.replace(/bin\/node$/, 'lib/node_modules/'))('playwright'); }
const [work, s, e, st] = [process.argv[2], ...process.argv.slice(3).map(Number)], here = path.dirname(fileURLToPath(import.meta.url));
const page_ = `<!doctype html><body style="margin:0;background:#000"><canvas id=c></canvas><script type=importmap>{"imports":{"three":"/nm/three/build/three.module.js"}}</script><script type=module>
import { createEmbers } from '/embers.js'; const shot = await (await fetch('/shot.json')).json(); const r = createEmbers(shot, document.getElementById('c')); window.grab = (f) => { r(f); return document.getElementById('c').toDataURL('image/png'); }; window.ready = true;</script>`;
const srv = http.createServer((q, r) => {
  const u = q.url.split('?')[0]; if (u === '/') { r.setHeader('content-type', 'text/html'); return r.end(page_); }
  const f = u === '/shot.json' ? path.join(work, 'shot.json') : u.startsWith('/nm/') ? path.join(work, 'node_modules', path.normalize(u.slice(4))) : path.join(here, path.normalize(u));
  if (!fs.existsSync(f)) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', f.endsWith('.js') ? 'text/javascript' : 'application/json'); fs.createReadStream(f).pipe(r);
}).listen(0, '127.0.0.1');
await new Promise((k) => srv.once('listening', k));
const b = await pw.chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage();
p.on('pageerror', (x) => console.error('page error', x.message)); p.on('console', (m) => m.type() === 'error' && console.error(m.text()));
await p.goto(`http://127.0.0.1:${srv.address().port}/`); await p.waitForFunction('window.ready', null, { timeout: 30000 });
fs.mkdirSync(path.join(work, 'embers'), { recursive: true }); const t = Date.now();
for (let f = s; f < e; f += st) fs.writeFileSync(path.join(work, 'embers', String(f).padStart(4, '0') + '.png'), Buffer.from((await p.evaluate((n) => window.grab(n), f)).split(',')[1], 'base64'));
console.log(`embers ${s}-${e} in ${((Date.now() - t) / 1000).toFixed(1)}s`); await b.close(); srv.close();
