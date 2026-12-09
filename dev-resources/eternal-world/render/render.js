// Deterministic frame renderer: static server + headless Chrome (SwiftShader WebGL2) -> JPEG frames on disk.
// usage: node render.js --shots shots.json --out dir            (test shots)
//        node render.js --from 0 --to 5784 --out frames --step 1  (video frames; resumable)
const http = require('http'), fs = require('fs'), path = require('path'), puppeteer = require('puppeteer');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ROOT = __dirname, out = arg('out', 'out'); fs.mkdirSync(out, { recursive: true });
const types = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.bin': 'application/octet-stream' };
const server = http.createServer((req, res) => {
  const p = path.join(ROOT, decodeURIComponent(req.url.split('?')[0]).replace(/^\/+/, '') || 'index.html');
  fs.readFile(p, (e, d) => { if (e) { res.writeHead(404); res.end(); } else { res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); res.end(d); } });
});
(async () => {
  await new Promise((r) => server.listen(0, r)); const port = server.address().port;
  const b = await puppeteer.launch({ headless: 'new', protocolTimeout: 900000, args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-dev-shm-usage', '--js-flags=--max-old-space-size=2048'] });
  const page = await b.newPage(); await page.setViewport({ width: 1280, height: 720 });
  page.on('console', (m) => { const t = m.text(); if (!/GPU stall|ReadPixels/.test(t)) console.log('[page]', t.slice(0, 300)); });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message.slice(0, 500)));
  await page.goto(`http://127.0.0.1:${port}/index.html?${arg('q', '')}`);
  const t0 = Date.now();
  await page.waitForFunction('window.R && window.R.ready', { timeout: 600000 });
  console.log('init ms', Date.now() - t0);
  const save = (name, d) => fs.writeFileSync(path.join(out, name), Buffer.from(d.split(',')[1], 'base64'));
  if (arg('shots')) {
    const shots = JSON.parse(fs.readFileSync(arg('shots'), 'utf8'));
    for (const s of shots) { const t = Date.now(); const d = await page.evaluate((s) => window.R.shot(s), s); save(s.name + '.jpg', d); console.log(s.name, Date.now() - t, 'ms'); }
  } else {
    const from = +arg('from', 0), to = +arg('to', 10), step = +arg('step', 1), q = +arg('q', 0.93);
    // simulate (physics) from frame 0 up to 'from' without rendering
    await page.evaluate((f) => window.R.warm(f), from);
    for (let i = from; i < to; i += step) {
      const fn = path.join(out, String(i).padStart(5, '0') + '.jpg');
      const t = Date.now(); const d = await page.evaluate((i, q) => window.R.frame(i, q), i, q);
      save(path.basename(fn), d);
      if (i % 12 === 0) console.log('frame', i, Date.now() - t, 'ms');
    }
  }
  await b.close(); server.close();
})().catch((e) => { console.log('FATAL', e); process.exit(1); });
