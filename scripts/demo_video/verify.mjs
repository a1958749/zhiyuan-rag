// Check a rendered MP4: container boxes, duration, seeking, audio; save sample frames to out/check/.
//   node verify.mjs out.mp4 [t1 t2 ...]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launch, sleep } from './cdp.mjs';
import { startServer } from './server.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const [name, ...times] = process.argv.slice(2);
const file = path.join(HERE, 'out', name);
const buf = fs.readFileSync(file);

// top-level boxes and the movie header's duration
const boxes = [];
let mvhd = null;
for (let off = 0; off + 8 <= buf.length;) {
  let size = buf.readUInt32BE(off);
  const type = buf.toString('latin1', off + 4, off + 8);
  if (size === 1) size = Number(buf.readBigUInt64BE(off + 8));
  if (size === 0) size = buf.length - off;
  boxes.push(type);
  if (type === 'moov') {
    const i = buf.indexOf('mvhd', off, 'latin1');
    if (i > 0) {
      const v = buf[i + 4];
      const ts = v === 1 ? buf.readUInt32BE(i + 24) : buf.readUInt32BE(i + 16);
      const du = v === 1 ? Number(buf.readBigUInt64BE(i + 28)) : buf.readUInt32BE(i + 20);
      mvhd = { timescale: ts, duration: du, secs: du / ts };
    }
  }
  off += size;
}
const counts = boxes.reduce((m, b) => ({ ...m, [b]: (m[b] || 0) + 1 }), {});
console.log('size', (buf.length / 1e6).toFixed(1), 'MB; boxes', JSON.stringify(counts), '; mvhd', JSON.stringify(mvhd));

const server = await startServer(8792);
const cdp = await launch({ port: 9338 });
try {
  await cdp.send('Page.enable');
  await cdp.send('Page.navigate', { url: 'http://127.0.0.1:8792/demo/compose.html?verify=1' });   // any same-origin page
  await sleep(800);
  const info = await cdp.evaluate(`(async () => {
    window.__status = { phase: 'verify' };
    document.body.innerHTML = '';
    const v = document.createElement('video');
    v.muted = true; v.preload = 'auto'; v.src = '/demo/out/${name}';
    document.body.appendChild(v);
    await new Promise((res, rej) => { v.onloadedmetadata = res; v.onerror = () => rej(new Error('video error ' + (v.error && v.error.message))); });
    const raw = v.duration;
    await v.play(); await new Promise((r) => setTimeout(r, 1500)); v.pause();
    const audioBytes = v.webkitAudioDecodedByteCount, videoBytes = v.webkitVideoDecodedByteCount;
    return { raw, w: v.videoWidth, h: v.videoHeight, audioBytes, videoBytes, seekable: v.seekable.length ? v.seekable.end(0) : 0 };
  })()`);
  console.log('video', JSON.stringify(info));
  fs.mkdirSync(path.join(HERE, 'out', 'check'), { recursive: true });
  for (const t of times) {
    const data = await cdp.evaluate(`(async () => {
      const v = document.querySelector('video');
      v.currentTime = ${Number(t)};
      await new Promise((res) => { v.onseeked = res; });
      await new Promise((r) => setTimeout(r, 150));
      const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext('2d').drawImage(v, 0, 0);
      return { at: v.currentTime, url: c.toDataURL('image/jpeg', 0.9) };
    })()`);
    const out = path.join(HERE, 'out', 'check', `${path.parse(name).name}_${String(t).replace('.', '_')}.jpg`);
    fs.writeFileSync(out, Buffer.from(data.url.split(',')[1], 'base64'));
    console.log(`frame @${data.at.toFixed(2)} -> ${path.relative(HERE, out)}`);
  }
} catch (e) {
  console.error('FAILED', e.message);
  process.exitCode = 1;
} finally {
  cdp.close();
  server.close();
}
