// Render an EDL into an MP4 in headless Edge (canvas + MediaRecorder, real time).
//   node compose.mjs [edl.json] [out.mp4] [video bits per second]
import { launch, sleep } from './cdp.mjs';
import { startServer } from './server.mjs';

const [edl = 'edl.json', out = 'agent-harness-demo.mp4', vbr = '5000000'] = process.argv.slice(2);
const PORT = 8791;
const server = await startServer(PORT);
const cdp = await launch({ port: 9337 });
try {
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  cdp.on('Runtime.consoleAPICalled', (e) => {
    if (e.type === 'error' || e.type === 'warning') console.log(`[page ${e.type}]`, e.args.map((a) => a.value ?? a.description).join(' '));
  });
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${PORT}/demo/compose.html?edl=/demo/out/${edl}&out=${out}&vbr=${vbr}` });
  const t0 = Date.now();
  let last = '';
  for (;;) {
    await sleep(5000);
    const s = await cdp.evaluate('window.__status');
    const line = `${s.phase} t=${(s.t || 0).toFixed(1)} draws=${s.draws} misses=${s.misses}` + (s.bytes ? ` bytes=${s.bytes}` : '');
    if (line !== last) console.log(`[${Math.round((Date.now() - t0) / 1000)}s] ${line}`);
    last = line;
    if (s.phase === 'done') { console.log(`done: ${out}, ${(s.bytes / 1e6).toFixed(1)} MB, wall ${s.wallSecs?.toFixed(1)} s`); break; }
    if (s.phase === 'error') { console.error(s.error); process.exitCode = 1; break; }
    if (Date.now() - t0 > 20 * 60 * 1000) { console.error('timeout'); process.exitCode = 1; break; }
  }
} finally {
  cdp.close();
  server.close();
}
