// Build the edit decision list for the demo video from the recorded scenes and the narration clips.
//   node edit.mjs [scene ...]   -> out/edl.json (all scenes, or only those named, for a test render)
// Each scene's real recording time is mapped onto the output timeline piece by piece:
//   - between two cues the recording plays at 1x;
//   - a stretch that waits for the model (an AUTO cue such as 'sent') is sped up to fit its narration,
//     keeping the first and last second at 1x, and gets a badge with the speed and the real duration;
//   - if a cue's narration is longer than its stretch, the last frame is held until the voice is done.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { LABELS, NARRATION, AUTO_CUES } from './storyboard.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'out');
const ORDER = ['s00_title', 's01_readme', 's02_serve', 's03_agent', 's04_r0', 's05_kb', 's06_cli', 's07_eval',
  's08_replay', 's09_results', 's10_end'];
const LEAD = 0.25;      // voice starts this long after its cue
const GAP = 0.2;        // between two sentences of one cue
const FPS = 30;
const FADE = 0.35;      // cross-fade between scenes
const MIN_SCENE = { s10_end: 9 };   // seconds on screen at least

const DUR = {};
for (const row of fs.readFileSync(path.join(OUT, 'audio_durations.tsv'), 'utf8').trim().split(/\r?\n/)) {
  const [id, secs] = row.split('\t');
  DUR[id] = Number(secs);
}
const clipsOf = (scene, cue) => (NARRATION[scene]?.[cue] || []).map((text, i) => {
  const id = `${scene}__${cue}__${i}`;
  if (!(id in DUR)) throw new Error('no audio for ' + id);
  return { id, text, dur: DUR[id] };
});
const narrLen = (clips) => clips.length ? LEAD + clips.reduce((s, c) => s + c.dur, 0) + GAP * (clips.length - 1) : 0;
const fmtSecs = (s) => s >= 60 ? `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒` : `${Math.round(s)} 秒`;

const only = process.argv.slice(2);
const scenes = only.length ? ORDER.filter((s) => only.includes(s)) : ORDER;
const edl = { fps: FPS, width: 1920, height: 1080, frameH: 936, fade: FADE, scenes: [], images: [], audio: [],
  captions: [], badges: [] };
let T = 0;

for (const id of scenes) {
  const j = JSON.parse(fs.readFileSync(path.join(OUT, 'frames', id, 'scene.json'), 'utf8'));
  const cues = [...j.cues].sort((a, b) => a.t - b.t);
  if (cues.at(-1).name !== 'end') throw new Error(id + ': last cue is not end');
  for (const c of cues) {
    if (c.name !== 'start' && c.name !== 'end' && !NARRATION[id]?.[c.name] && !/^(cmd|done)\d$/.test(c.name)) {
      console.warn(`${id}: cue ${c.name} has no narration`);
    }
  }
  const t0 = T;
  const pieces = [];            // { r0, r1, o0, o1 } real -> output, linear; a hold has r0 === r1
  let o = T;
  for (let i = 0; i < cues.length - 1; i++) {
    const c = cues[i], next = cues[i + 1];
    const L = Math.max(0, next.t - c.t);
    const clips = clipsOf(id, c.name);
    const need = narrLen(clips);
    const cueOut = o;
    const target = Math.max(need + 0.8, 4);
    if (AUTO_CUES.has(c.name) && L - target > 1.5) {
      const head = 1.2, tail = 0.8;
      const midReal = L - head - tail, midOut = target - head - tail;
      pieces.push({ r0: c.t, r1: c.t + head, o0: o, o1: o + head });
      pieces.push({ r0: c.t + head, r1: next.t - tail, o0: o + head, o1: o + head + midOut });
      pieces.push({ r0: next.t - tail, r1: next.t, o0: o + head + midOut, o1: o + target });
      const speed = midReal / midOut;
      edl.badges.push({ t0: o + head, t1: o + head + midOut, text: `⏩ ${speed.toFixed(1)}× 加速 · 实际用时 ${fmtSecs(L)}` });
      console.log(`${id}/${c.name}: ${L.toFixed(1)} s -> ${target.toFixed(1)} s (${speed.toFixed(1)}x)`);
      o += target;
    } else {
      pieces.push({ r0: c.t, r1: next.t, o0: o, o1: o + L });
      o += L;
    }
    const short = need + 0.3 - (o - cueOut);
    if (short > 0) {
      pieces.push({ r0: next.t, r1: next.t, o0: o, o1: o + short });
      console.log(`${id}/${c.name}: hold ${short.toFixed(2)} s for the narration`);
      o += short;
    }
    let at = cueOut + LEAD;
    clips.forEach((clip, k) => {
      edl.audio.push({ t: at, url: `/demo/out/audio/${clip.id}.wav`, dur: clip.dur });
      const last = k === clips.length - 1;
      edl.captions.push({ t0: at, t1: last ? at + clip.dur + 0.5 : at + clip.dur + GAP, text: clip.text });
      at += clip.dur + GAP;
    });
  }
  if (MIN_SCENE[id] && o - t0 < MIN_SCENE[id]) {   // e.g. the end card: long enough to read
    pieces.push({ r0: cues.at(-1).t, r1: cues.at(-1).t, o0: o, o1: t0 + MIN_SCENE[id] });
    o = t0 + MIN_SCENE[id];
  }
  const t1 = o;
  // frames: each one is shown from its mapped time until the next frame
  const start = cues[0].t, end = cues.at(-1).t;
  const toOut = (t) => {
    for (const p of pieces) if (p.r1 > p.r0 && t >= p.r0 && t < p.r1) return p.o0 + (t - p.r0) * (p.o1 - p.o0) / (p.r1 - p.r0);
    return null;
  };
  const frames = [...j.frames].sort((a, b) => a.t - b.t);
  const before = frames.filter((f) => f.t < start).at(-1) || frames[0];
  const imgs = [{ t: t0, url: `/demo/out/frames/${id}/${before.file}` }];
  for (const f of frames) {
    if (f.t < start || f.t >= end) continue;
    const t = toOut(f.t);
    if (t !== null) imgs.push({ t, url: `/demo/out/frames/${id}/${f.file}` });
  }
  // keep the last frame of every 1/FPS bucket: the rest would never be drawn
  const kept = [];
  for (const im of imgs) {
    if (kept.length && Math.floor(kept.at(-1).t * FPS) === Math.floor(im.t * FPS)) kept[kept.length - 1] = im;
    else kept.push(im);
  }
  edl.images.push(...kept);
  edl.scenes.push({ id, label: LABELS[id] || '', t0, t1 });
  console.log(`${id.padEnd(12)} ${t0.toFixed(1).padStart(6)} -> ${t1.toFixed(1).padStart(6)}  (${(t1 - t0).toFixed(1)} s, ${kept.length} images)`);
  T = t1;
}
edl.duration = T;
// captions never overlap: one ends where the next begins
edl.captions.sort((a, b) => a.t0 - b.t0);
for (let i = 0; i < edl.captions.length - 1; i++) edl.captions[i].t1 = Math.min(edl.captions[i].t1, edl.captions[i + 1].t0);
edl.images.sort((a, b) => a.t - b.t);
fs.writeFileSync(path.join(OUT, only.length ? 'edl_test.json' : 'edl.json'), JSON.stringify(edl));
console.log(`total ${T.toFixed(1)} s, ${edl.images.length} images, ${edl.audio.length} clips -> ${only.length ? 'edl_test.json' : 'edl.json'}`);
