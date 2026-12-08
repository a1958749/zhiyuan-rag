// Record the demo scenes from a headless Edge via the DevTools screencast.
//   node record.mjs            -> all scenes
//   node record.mjs web term   -> groups: cards, docs, web (s03-s05, one browser session), term
// Output: out/frames/<scene>/{000000.jpg..., scene.json}. Needs `harness serve` on :8765 for the web scenes.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launch, sleep } from './cdp.mjs';
import { startServer } from './server.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'out');
const W = 1600, H = 780, DSF = 1.2;              // 1920 x 936 frames; the editor adds a 144 px caption band
const APP = 'http://127.0.0.1:8765/';
const DEMO = 'http://127.0.0.1:8790/demo/';
const Q_FAISS = 'How do I persist a FAISS vector store to disk with LangChain and load it again later?';
const Q_KB = '谁可以批准生产回滚？回滚命令是什么？';
const KB_FILES = ['deploy-runbook.md', 'oncall-faq.md', 'incident-levels.md']
  .map((f) => path.resolve(HERE, '..', '..', 'examples', 'team-ops', f));

// ---------------------------------------------------------------- narration lengths (seconds per scene/cue)
const NARR = {};
for (const row of fs.readFileSync(path.join(OUT, 'audio_durations.tsv'), 'utf8').trim().split(/\r?\n/)) {
  const [id, secs] = row.split('\t');
  const [scene, cue] = id.split('__');
  NARR[scene] = NARR[scene] || {};
  NARR[scene][cue] = (NARR[scene][cue] || 0) + Number(secs) + 0.2;
}
const narr = (scene, cue) => (NARR[scene] && NARR[scene][cue]) || 0;

// ---------------------------------------------------------------- cursor drawn into every page
const CURSOR_JS = `(() => {
  const install = () => {
    if (document.getElementById('__demo_cursor')) return;
    const c = document.createElement('div');
    c.id = '__demo_cursor';
    c.innerHTML = '<svg width="28" height="28" viewBox="0 0 24 24"><path d="M4 2l15 11.5-6.6 1.1 3.9 7.2-2.6 1.4-3.9-7.3L4 20.6z" fill="#111" stroke="#fff" stroke-width="1.4" stroke-linejoin="round"/></svg>';
    Object.assign(c.style, { position: 'fixed', left: '0', top: '0', zIndex: 2147483647, pointerEvents: 'none',
      filter: 'drop-shadow(0 1px 2px rgba(0,0,0,.35))', willChange: 'transform' });
    document.documentElement.appendChild(c);
    const cur = { x: window.__cx ?? 820, y: window.__cy ?? 420, el: c,
      place() { c.style.transform = 'translate(' + (this.x - 4) + 'px,' + (this.y - 2) + 'px)'; },
      glide(x, y, ms) {
        return new Promise((res) => {
          const x0 = this.x, y0 = this.y, t0 = performance.now();
          const step = (now) => {
            const k = Math.min(1, (now - t0) / ms), e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
            this.x = x0 + (x - x0) * e; this.y = y0 + (y - y0) * e; this.place();
            k < 1 ? requestAnimationFrame(step) : res();
          };
          requestAnimationFrame(step);
        });
      },
      ripple() {
        const r = document.createElement('div');
        Object.assign(r.style, { position: 'fixed', left: (this.x - 18) + 'px', top: (this.y - 18) + 'px', width: '36px',
          height: '36px', borderRadius: '50%', border: '3px solid rgba(42,91,215,.85)', zIndex: 2147483646,
          pointerEvents: 'none', transition: 'transform .45s ease-out, opacity .45s ease-out', transform: 'scale(.3)' });
        document.documentElement.appendChild(r);
        requestAnimationFrame(() => { r.style.transform = 'scale(1.4)'; r.style.opacity = '0'; });
        setTimeout(() => r.remove(), 600);
      },
      hide() { c.style.display = 'none'; },
    };
    cur.place();
    window.__cursor = cur;
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install); else install();
})();`;

// ---------------------------------------------------------------- browser + recording
const server = await startServer(8790);
const cdp = await launch({ port: 9335 });
await cdp.send('Page.enable');
await cdp.send('Runtime.enable');
await cdp.send('DOM.enable');
await cdp.send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: DSF, mobile: false });
await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: CURSOR_JS });
await cdp.send('Page.setInterceptFileChooserDialog', { enabled: true });
cdp.on('Page.javascriptDialogOpening', () => cdp.send('Page.handleJavaScriptDialog', { accept: true }));
cdp.on('Page.fileChooserOpened', (e) => {
  cdp.send('DOM.setFileInputFiles', { files: KB_FILES, backendNodeId: e.backendNodeId })
    .catch((err) => console.error('file chooser:', err.message));
});

let rec = null;
cdp.on('Page.screencastFrame', (f) => {
  cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
  if (!rec) return;
  const file = String(rec.frames.length).padStart(6, '0') + '.jpg';
  fs.writeFileSync(path.join(rec.dir, file), Buffer.from(f.data, 'base64'));
  rec.frames.push({ file, t: Date.now() / 1000 });
});

const ev = (expr) => cdp.evaluate(expr);
async function waitFor(expr, timeout = 30000, what = expr) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    try { if (await ev(`!!(${expr})`)) return; } catch {}
    await sleep(150);
  }
  throw new Error('timeout waiting for ' + what);
}
async function nav(url, ready = 'document.readyState === "complete"') {
  await cdp.send('Page.navigate', { url });
  await sleep(300);
  await waitFor(ready, 30000, 'load ' + url);
  await sleep(300);
}
async function startScene(id) {
  const dir = path.join(OUT, 'frames', id);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  rec = { id, dir, frames: [], cues: [], last: null };
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 85, maxWidth: 1920, maxHeight: 936, everyNthFrame: 1 });
  await ev('window.__cursor && (window.__cursor.x += 0.5, window.__cursor.place(), true)');   // force a first frame
  await sleep(120);
  await mark('start');
  console.log(`scene ${id}`);
}
async function mark(name) {
  // let the previous cue's narration finish first (the recorder paces itself to the voice)
  if (rec.last) {
    const wait = narr(rec.id, rec.last.name) + 0.4 - (Date.now() / 1000 - rec.last.t);
    if (wait > 0) await sleep(wait * 1000);
  }
  rec.last = { name, t: Date.now() / 1000 };
  rec.cues.push(rec.last);
}
async function finishNarration(pad = 0.6) {
  const until = Math.max(...rec.cues.map((c) => c.t + narr(rec.id, c.name))) + pad;
  const wait = until - Date.now() / 1000;
  if (wait > 0) await sleep(wait * 1000);
}
async function endScene(pad = 0.6) {
  await finishNarration(pad);
  rec.cues.push({ name: 'end', t: Date.now() / 1000 });
  await cdp.send('Page.stopScreencast');
  await sleep(250);
  fs.writeFileSync(path.join(rec.dir, 'scene.json'), JSON.stringify({ id: rec.id, frames: rec.frames, cues: rec.cues }, null, 1));
  console.log(`  ${rec.frames.length} frames, ${(rec.cues.at(-1).t - rec.cues[0].t).toFixed(1)} s`);
  rec = null;
}

// ---------------------------------------------------------------- pointer + keyboard
const centerOf = (sel) => ev(`(() => { const el = ${sel.startsWith('(') ? sel : `document.querySelector(${JSON.stringify(sel)})`};
  if (!el) return null; const r = el.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
async function glide(target, ms = 700) {
  const p = typeof target === 'string' ? await centerOf(target) : target;
  if (!p) throw new Error('no element ' + target);
  await ev(`window.__cursor.glide(${p.x}, ${p.y}, ${ms})`);
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p.x, y: p.y });
  return p;
}
async function click(target, ms = 700) {
  const p = await glide(target, ms);
  await sleep(120);
  await ev('window.__cursor.ripple()');
  await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p.x, y: p.y, button: 'left', clickCount: 1 });
  await sleep(60);
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p.x, y: p.y, button: 'left', clickCount: 1 });
  await sleep(200);
}
async function type(text, cps = 22) {
  for (const ch of text) {
    await cdp.send('Input.insertText', { text: ch });
    await sleep(1000 / cps * (0.6 + Math.random() * 0.8));
  }
}
async function scrollTo(expr, block = 'center') {
  await ev(`(${expr}).scrollIntoView({ behavior: 'smooth', block: '${block}' })`);
  await sleep(900);
}
async function scrollBy(container, dy, ms = 1500) {
  await ev(`new Promise((res) => { const el = ${container}; const y0 = el === window ? scrollY : el.scrollTop, t0 = performance.now();
    const step = (now) => { const k = Math.min(1, (now - t0) / ${ms}), e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const y = y0 + ${dy} * e; el === window ? scrollTo(0, y) : (el.scrollTop = y); k < 1 ? requestAnimationFrame(step) : res(); };
    requestAnimationFrame(step); })`);
}
const byText = (sel, text) => `[...document.querySelectorAll(${JSON.stringify(sel)})].find((e) => e.textContent.includes(${JSON.stringify(text)}))`;
const notBusy = `!document.getElementById('send').classList.contains('busy')`;

// ---------------------------------------------------------------- scenes
async function card(id, kind) {
  await nav(`${DEMO}card.html?k=${kind}`, 'window.__ready');
  await ev('window.__cursor && window.__cursor.hide()');
  await startScene(id);
  await sleep(1500);
  await endScene(0.8);
}

async function readme() {
  await nav(`${DEMO}out/readme.html`, 'document.readyState === "complete" && [...document.images].every((i) => i.complete)');
  await ev('window.__cx = 900; window.__cy = 600; true');
  await startScene('s01_readme');
  await sleep(800);
  const img = await ev(`(() => { const r = document.images[0].getBoundingClientRect(); return { l: r.left, t: r.top, w: r.width, h: r.height }; })()`);
  await scrollBy('window', img.t - 90, 1400);
  const box = await ev(`(() => { const r = document.images[0].getBoundingClientRect(); return { l: r.left, t: r.top, w: r.width, h: r.height }; })()`);
  await glide({ x: box.l + box.w * 0.42, y: box.t + box.h * 0.30 }, 900);   // the A2 interval
  await sleep(4200);
  await glide({ x: box.l + box.w * 0.80, y: box.t + box.h * 0.30 }, 900);   // its token bar
  await sleep(3000);
  await scrollBy('window', box.h - 40, 1600);
  await ev(`(${byText('tr', 'Agent，3 个检索工具')}).classList.add('hl')`);
  await glide(`(${byText('tr', 'Agent，3 个检索工具')})`, 900);
  await mark('table');
  await sleep(1200);
  await endScene();
}

async function results() {
  await nav(`${DEMO}out/results.html`);
  await ev('window.__cx = 700; window.__cy = 500; true');
  await startScene('s09_results');
  await sleep(700);
  await scrollTo(byText('h2', '3. 配对比较'), 'start');
  await sleep(600);
  await ev(`(${byText('tr', 'A2 − R0-wide')}).classList.add('hl')`);
  await glide(`(${byText('tr', 'A2 − R0-wide')})`, 900);
  await mark('d0');
  await scrollTo(byText('h2', '6. D0'), 'start');
  await sleep(1500);
  await scrollTo(byText('tr', '两边都没检索到'), 'center');
  await ev(`(${byText('tr', '两边都没检索到')}).classList.add('hl')`);
  await glide(`(${byText('tr', '两边都没检索到')})`, 900);
  await sleep(1500);
  await mark('cost');
  await scrollTo(byText('h2', '4. 成本'), 'start');
  await ev(`(${byText('tr', '合计 token')}).classList.add('hl')`);
  await glide(`(${byText('tr', '合计 token')})`, 900);
  await endScene();
}

async function terminal(id) {
  await nav(`${DEMO}terminal.html`, 'window.__ready');
  await ev('window.__cursor && window.__cursor.hide()');
  await startScene(id);
  rec.cues = [];                                  // the terminal page marks its own cues
  rec.last = null;
  const cues = await ev(`window.__play(${JSON.stringify(id)}, ${JSON.stringify(NARR[id] || {})})`);
  rec.cues.push(...cues);
  rec.cues.unshift({ name: 'start', t: cues[0].t - 0.3 });
  await endScene(0.4);
}

async function web() {
  await nav(APP, `document.querySelector('#model-line .dot') && document.querySelectorAll('.example').length > 0`);
  await ev('window.__cx = 1100; window.__cy = 380; true');
  await nav(APP, `document.querySelector('#model-line .dot') && document.querySelectorAll('.example').length > 0`);

  // ---- s03: the agent answers, citations are checked, a citation is opened
  await startScene('s03_agent');
  await sleep(500);
  await glide('#kb-select', 900); await sleep(1800);
  await glide('#history', 800); await sleep(1500);
  await glide('#cond-picker', 900); await sleep(1600);
  await glide(`(${byText('#cond-picker .cond', 'R0')})`, 500);
  await mark('example');
  await click('.example');
  await sleep(1500);
  await mark('sent');
  await click('#send');
  await glide({ x: 900, y: 520 }, 800);
  await waitFor(notBusy, 300000, 'agent answer');
  await sleep(800);
  await mark('done');
  const lastTurn = `document.querySelector('.turn:last-child')`;
  const toggle = `${lastTurn}.querySelector('.step-toggle')`;
  await scrollTo(toggle);
  await click(`(${toggle})`);                     // the timeline folds away once the answer is in: open it again
  await sleep(700);
  const check = `[...${lastTurn}.querySelectorAll('.tl-item')].at(-1)`;   // the citation check, done by the harness
  await scrollTo(check);
  await glide(`(${check})`, 900);
  await sleep(3000);
  await scrollBy(`document.getElementById('scroll')`, 420, 2200);
  await sleep(1500);
  await mark('cite');
  await scrollTo(`${lastTurn}.querySelector('.answer-body .cite')`);
  await click(`(${lastTurn}.querySelector('.answer-body .cite'))`);
  await waitFor(`document.getElementById('drawer').classList.contains('open') && !document.getElementById('drawer-body').textContent.startsWith('读取中')`, 20000, 'drawer');
  await glide({ x: 1330, y: 360 }, 900);
  await finishNarration(0.8);
  await click('#drawer-close');
  await sleep(900);
  await endScene(0.3);

  // ---- s04: the same question, single-shot RAG
  await startScene('s04_r0');
  await click(`(${byText('#cond-picker .cond', 'R0')})`);
  await sleep(400);
  await click('#input');
  await type(Q_FAISS, 30);
  await sleep(500);
  await mark('sent');
  await click('#send');
  await waitFor(notBusy, 180000, 'R0 answer');
  await sleep(600);
  await mark('done');
  await scrollTo(`document.querySelector('.turn:last-child .step-toggle')`);
  await glide(`(document.querySelector('.turn:last-child .step-toggle'))`, 900);
  await endScene();

  await kbScene();
}

async function kbScene() {
  // ---- s05: upload files, build a knowledge base, ask with citations, switch back
  await startScene('s05_kb');
  await glide('#kb-upload', 900);
  await mark('picked');
  await click('#kb-upload');
  await waitFor(`!document.getElementById('kb-name').hidden`, 10000, 'name form');
  await sleep(1200);
  await click('#kb-name-input');
  await ev(`document.getElementById('kb-name-input').select()`);
  await type('team-ops', 9);
  await sleep(600);
  await click('#kb-go');
  await waitFor(`document.getElementById('kb-status').textContent.includes('已切换')`, 120000, 'kb switch');
  await sleep(500);
  await mark('built');
  await glide('#hero-title', 900);
  await sleep(1800);
  await glide('#kb-status', 800);
  await mark('ask');
  await click(`(${byText('#cond-picker .cond', 'A2')})`);   // back to the agent (s04 left R0 selected)
  await sleep(300);
  await click('#input');
  await type(Q_KB, 7);
  await sleep(500);
  await mark('sent');
  await click('#send');
  await glide({ x: 900, y: 520 }, 800);
  await waitFor(notBusy, 180000, 'kb answer');
  await sleep(700);
  await mark('done');
  await scrollBy(`document.getElementById('scroll')`, 300, 1800);
  await sleep(1200);
  await mark('cite');
  await scrollTo(`document.querySelector('.turn:last-child .answer-body .cite')`);
  await click(`(document.querySelector('.turn:last-child .answer-body .cite'))`);
  await waitFor(`document.getElementById('drawer').classList.contains('open') && !document.getElementById('drawer-body').textContent.startsWith('读取中')`, 20000, 'drawer');
  await glide({ x: 1330, y: 360 }, 900);
  await finishNarration(0.6);
  await click('#drawer-close');
  await sleep(700);
  await mark('back');
  await click('#kb-select', 800);
  await ev(`(() => { const s = document.getElementById('kb-select'); s.value = 'freshstack-langchain'; s.dispatchEvent(new Event('change')); return true; })()`);
  await waitFor(`document.getElementById('hero-title').textContent.includes('LangChain')`, 60000, 'switch back');
  await glide('#hero-title', 900);
  await endScene(1.0);
}

// ---------------------------------------------------------------- run
const groups = process.argv.slice(2);
const want = (g) => !groups.length || groups.includes(g);
try {
  if (want('cards')) { await card('s00_title', 'title'); await card('s10_end', 'end'); }
  if (want('docs')) { await readme(); await results(); }
  if (want('term')) { for (const id of ['s02_serve', 's06_cli', 's07_eval', 's08_replay']) await terminal(id); }
  for (const g of groups) if (/^s0[2678]_/.test(g)) await terminal(g);
  if (want('web')) await web();
  if (groups.includes('kb')) {                    // the KB scene alone, from a fresh page
    await nav(APP, `document.querySelector('#model-line .dot') && document.querySelectorAll('.example').length > 0`);
    await ev('window.__cx = 1100; window.__cy = 380; true');
    await nav(APP, `document.querySelector('#model-line .dot') && document.querySelectorAll('.example').length > 0`);
    await kbScene();
  }
} catch (err) {
  console.error('FAILED:', err.stack || err);
  process.exitCode = 1;
} finally {
  cdp.close();
  server.close();
}
