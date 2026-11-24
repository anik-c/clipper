// Clip editor: live 9:16 preview of the edit drawn on a canvas from the low-res proxy,
// draggable facecam / main boxes, caption + title styling, trim and cuts on a timeline and
// in the transcript. Nothing is encoded until "Export clip"; edits autosave to the server.
//
// Geometry and caption grouping mirror clipper/filtergraph.py and clipper/captions.py so the
// preview matches the exported file.
import { $, api, el, fmtTime } from "./util.js";

const CW = 1080, CH = 1920;
const ASS_EM = 0.636;       // libass draws a size-N font with an em of ~0.636*N px (measured, Montserrat)
const HANDLE = 22;          // canvas px of the resize handles (in 1080-wide units)
const SNAP = 0.012;
// Effects, as filtergraph.py.
const FADE = 0.4, VIGNETTE_ANGLE = 0.65, SLOW_ZOOM = 0.10, PUNCH_ZOOM = 0.15, PUNCH_EVERY = 4.0, PROGRESS_HEIGHT = 14;

const S = {
  jobId: null, n: 0, data: null, ed: null, video: null,
  undo: [], redo: [], lastCheckpoint: { key: null, at: 0 },
  region: "main", drag: null, sel: null, selCut: -1,
  saveTimer: null, saving: null, dirty: false, raf: 0, renderPoll: 0,
  captionBox: null, titleBox: null, wordsCache: { key: "", groups: [], words: [] },
  activeWord: -1, fontsLoaded: false,
};

// --------------------------------------------------------------------------- geometry

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** Source crop for a region: `src` shrunk around its centre to the shape of `dst` (as filtergraph.crop_box). */
function cropBox(src, dst, sw, sh) {
  let w = src.w * sw, h = src.h * sh;
  const target = (dst.w * CW) / (dst.h * CH);
  if (w / h > target) w = h * target; else h = w / target;
  const cx = (src.x + src.w / 2) * sw, cy = (src.y + src.h / 2) * sh;
  w = Math.min(w, sw); h = Math.min(h, sh);
  return { x: clamp(cx - w / 2, 0, sw - w), y: clamp(cy - h / 2, 0, sh - h), w, h };
}

function keptRanges(ed) {
  const kept = []; let t = ed.start;
  for (const [a, b] of ed.cuts) { if (a - t >= 0.05) kept.push([t, a]); t = Math.max(t, b); }
  if (ed.end - t >= 0.05) kept.push([t, ed.end]);
  return kept;
}
function srcToOut(t, ranges) {
  let off = 0;
  for (const [a, b] of ranges) { if (t >= a && t < b) return off + t - a; off += b - a; }
  return null;
}
function outToSrc(t, ranges) {
  let off = 0;
  for (const [a, b] of ranges) { if (t < off + (b - a)) return a + (t - off); off += b - a; }
  return ranges.length ? ranges[ranges.length - 1][1] : 0;
}
const outDuration = (ed) => keptRanges(ed).reduce((s, [a, b]) => s + b - a, 0);

function mergeRanges(ranges) {
  const out = [];
  for (const [a, b] of ranges.filter(([a, b]) => b - a >= 0.05).sort((p, q) => p[0] - q[0])) {
    if (out.length && a <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    else out.push([a, b]);
  }
  return out.map(([a, b]) => [+a.toFixed(3), +b.toFixed(3)]);
}
function subtractRange(ranges, a, b) {
  const out = [];
  for (const [x, y] of ranges) {
    if (y <= a || x >= b) out.push([x, y]);
    else { if (x < a) out.push([x, a]); if (y > b) out.push([b, y]); }
  }
  return mergeRanges(out);
}

// --------------------------------------------------------------------------- captions (as captions.py)

function captionGroups() {
  const ed = S.ed, c = ed.captions;
  const key = JSON.stringify([ed.start, ed.end, ed.cuts, c.max_words]);
  if (S.wordsCache.key === key) return S.wordsCache.groups;
  const ranges = keptRanges(ed);
  const words = [];
  for (const [s, e, text, censored] of S.data.words) {
    const begin = srcToOut(s, ranges);
    if (begin === null || !text) continue;
    let finish = srcToOut(Math.min(e, ed.end) - 1e-3, ranges);
    if (finish === null || finish < begin) finish = begin + 0.15;
    words.push({ start: begin, end: finish, text, censored: censored ?? text });
  }
  const maxChars = Math.max(10, 6 * c.max_words);
  const groups = []; let cur = [];
  for (const w of words) {
    const chars = cur.reduce((n, x) => n + x.text.length + 1, 0) + w.text.length;
    const gap = cur.length ? w.start - cur[cur.length - 1].end : 0;
    if (cur.length && (cur.length >= c.max_words || chars > maxChars || gap > 0.6)) { groups.push(cur); cur = []; }
    cur.push(w);
  }
  if (cur.length) groups.push(cur);
  const duration = outDuration(ed);
  groups.forEach((g, i) => {
    const next = i + 1 < groups.length ? groups[i + 1][0].start : duration;
    g.end = Math.min(Math.max(g[g.length - 1].end, g[g.length - 1].start + 0.2) + 0.25, next, duration);
  });
  S.wordsCache = { key, groups };
  return groups;
}

function cssFont(font, sizePx) {
  return `900 ${sizePx}px "${font.replace(/"/g, "")}", "Montserrat Black", "Montserrat", system-ui, sans-serif`;
}

/** Greedy wrap of word runs to a max width; returns lines of indexes. */
function wrap(ctx, texts, maxWidth) {
  const space = ctx.measureText(" ").width;
  const lines = [[]]; let width = 0;
  texts.forEach((t, i) => {
    const w = ctx.measureText(t).width;
    if (lines[lines.length - 1].length && width + space + w > maxWidth) { lines.push([]); width = 0; }
    width += (lines[lines.length - 1].length ? space : 0) + w;
    lines[lines.length - 1].push(i);
  });
  return lines;
}

/** Draws words centred at canvas y; returns the bounding box in canvas px. */
function drawText(ctx, k, texts, colors, style, y, scale = 1) {
  const size = style.size * ASS_EM * k * scale;
  ctx.font = cssFont(style.font, size);
  ctx.textBaseline = "middle"; ctx.textAlign = "left"; ctx.lineJoin = "round";
  const lines = wrap(ctx, texts, (CW - 140) * k);
  const lineH = size * 1.15, space = ctx.measureText(" ").width;
  const top = y - (lines.length * lineH) / 2;
  let box = { x0: Infinity, x1: -Infinity, y0: top, y1: top + lines.length * lineH };
  lines.forEach((idx, li) => {
    const widths = idx.map((i) => ctx.measureText(texts[i]).width);
    const total = widths.reduce((a, b) => a + b, 0) + space * (idx.length - 1);
    let x = CW * k / 2 - total / 2;
    const ly = top + lineH * (li + 0.5);
    box.x0 = Math.min(box.x0, x); box.x1 = Math.max(box.x1, x + total);
    idx.forEach((i, j) => {
      if (style.shadow) {
        ctx.fillStyle = "rgba(0,0,0,.41)";
        ctx.fillText(texts[i], x + style.shadow * k * scale, ly + style.shadow * k * scale);
      }
      if (style.outline) {
        ctx.strokeStyle = style.outline_color; ctx.lineWidth = 2 * style.outline * k * scale;
        ctx.strokeText(texts[i], x, ly);
      }
      ctx.fillStyle = colors[i];
      ctx.fillText(texts[i], x, ly);
      x += widths[j] + space;
    });
  });
  return box;
}

// --------------------------------------------------------------------------- drawing

const tiny = document.createElement("canvas");
tiny.width = 54; tiny.height = 96;
const scene = document.createElement("canvas");  // the video layers, before whole-frame effects

function regions() {
  return [["main", S.ed.main], ["facecam", S.ed.facecam]].filter(([, r]) => r);
}

// --------------------------------------------------------------------------- effects

/** Output-time spans shown punched in (as filtergraph.punch_segments). */
function punchSegments(lengths) {
  const bounds = [0];
  let t = 0;
  for (const len of lengths) {
    const n = Math.max(1, Math.round(len / PUNCH_EVERY));
    for (let i = 1; i <= n; i++) bounds.push(t + len * i / n);
    t += len;
  }
  const out = [];
  for (let i = 1; i < bounds.length - 1; i += 2) out.push([bounds[i], bounds[i + 1]]);
  return out;
}

function zoomAt(fx, tOut, ranges) {
  const lengths = ranges.map(([a, b]) => b - a), d = lengths.reduce((x, y) => x + y, 0);
  if (fx.zoom === "slow") return 1 + SLOW_ZOOM * Math.min(tOut / d, 1);
  if (fx.zoom === "punch") return punchSegments(lengths).some(([a, b]) => tOut >= a && tOut < b) ? 1 + PUNCH_ZOOM : 1;
  return 1;
}

/** One SVG colour-matrix filter per look, so canvas `filter: url(#fx-look-NAME)` matches the export. */
function defineLooks(looks) {
  const ns = "http://www.w3.org/2000/svg", defs = $("fx-defs");
  if (defs.dataset.ready) return;
  defs.dataset.ready = "1";
  for (const [name, look] of Object.entries(looks)) {
    const m = look.matrix, c = look.contrast, off = 0.5 - 0.5 * c;
    const f = document.createElementNS(ns, "filter");
    f.id = "fx-look-" + name; f.setAttribute("color-interpolation-filters", "sRGB");
    const cm = document.createElementNS(ns, "feColorMatrix");
    cm.setAttribute("type", "matrix");
    cm.setAttribute("values", [m[0], m[1], m[2], 0, 0, m[3], m[4], m[5], 0, 0, m[6], m[7], m[8], 0, 0, 0, 0, 0, 1, 0].join(" "));
    const ct = document.createElementNS(ns, "feComponentTransfer");  // contrast around mid-grey
    for (const ch of ["feFuncR", "feFuncG", "feFuncB"]) {
      const fn = document.createElementNS(ns, ch);
      fn.setAttribute("type", "linear"); fn.setAttribute("slope", c); fn.setAttribute("intercept", off);
      ct.append(fn);
    }
    f.append(cm, ct); defs.append(f);
  }
}
const lookFilter = (name) => (S.data?.looks?.[name] ? `url(#fx-look-${name})` : "none");

/** Darken towards the corners like ffmpeg `vignette`: brightness cos(angle * r / r_corner) ** 4. */
function drawVignette(ctx, w, h) {
  const r = Math.hypot(w / 2, h / 2), g = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, r);
  for (let i = 0; i <= 10; i++) g.addColorStop(i / 10, `rgba(0,0,0,${1 - Math.cos(VIGNETTE_ANGLE * i / 10) ** 4})`);
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
}

/** Composite the scene onto the preview with the zoom, colour look and vignette. */
function drawScene(ctx, src, w, h, fx, zoom) {
  ctx.save();
  ctx.filter = lookFilter(fx.look);
  ctx.translate(w / 2, h / 2); ctx.scale(zoom, zoom); ctx.translate(-w / 2, -h / 2);
  ctx.drawImage(src, 0, 0, w, h);
  ctx.restore();
  if (fx.vignette) drawVignette(ctx, w, h);
}

function syncLooks() {
  for (const b of document.querySelectorAll("#ed-looks [data-look]")) b.classList.toggle("on", b.dataset.look === S.ed.effects.look);
}

function buildLooks() {
  const names = ["none", ...Object.keys(S.data.looks)];
  $("ed-looks").replaceChildren(...names.map((name) => {
    const thumb = el("canvas", { width: 54, height: 96 });
    const b = el("button", { type: "button" }, [thumb, el("span", { textContent: name === "none" ? "None" : S.data.looks[name].label })]);
    b.dataset.look = name;
    b.onclick = () => { checkpoint("effects.look"); S.ed.effects.look = name; syncLooks(); changed(); };
    return b;
  }));
  syncLooks();
}

function drawLookThumbs() {
  if ($("ed-looks").closest(".tab").hidden) return;
  for (const c of document.querySelectorAll("#ed-looks canvas")) {
    const ctx = c.getContext("2d");
    ctx.filter = lookFilter(c.parentElement.dataset.look);
    ctx.drawImage(scene, 0, 0, c.width, c.height);
  }
}

// --------------------------------------------------------------------------- preview

function draw() {
  const canvas = $("ed-canvas"), out = canvas.getContext("2d");
  out.setTransform(1, 0, 0, 1, 0, 0);
  out.fillStyle = "#000"; out.fillRect(0, 0, canvas.width, canvas.height);
  const ed = S.ed;
  if (!ed) return;
  if (scene.width !== canvas.width || scene.height !== canvas.height) {
    scene.width = canvas.width; scene.height = canvas.height;
  }
  let ctx = scene.getContext("2d");
  const k = canvas.width / CW, v = S.video;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  const ready = v && v.readyState >= 2 && v.videoWidth;
  const vw = v?.videoWidth || 16, vh = v?.videoHeight || 9;

  const covers = ed.main.dst.w >= 0.999 && ed.main.dst.h >= 0.999;
  if (!covers) {
    if (ed.background === "blur" && ready) {
      const t = tiny.getContext("2d");
      const scale = Math.max(tiny.width / vw, tiny.height / vh);
      t.drawImage(v, (tiny.width - vw * scale) / 2, (tiny.height - vh * scale) / 2, vw * scale, vh * scale);
      ctx.filter = "blur(10px) brightness(0.88)";
      ctx.drawImage(tiny, -30, -30, canvas.width + 60, canvas.height + 60);
      ctx.filter = "none";
    } else {
      ctx.fillStyle = ed.background === "color" ? ed.background_color : "#111";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
  }
  for (const [, r] of regions()) {
    const dx = r.dst.x * CW * k, dy = r.dst.y * CH * k, dw = r.dst.w * CW * k, dh = r.dst.h * CH * k;
    if (ready) {
      const c = cropBox(r.src, r.dst, vw, vh);
      ctx.drawImage(v, c.x, c.y, c.w, c.h, dx, dy, dw, dh);
    } else {
      ctx.fillStyle = "#222"; ctx.fillRect(dx, dy, dw, dh);
    }
    if (r.border) {
      const b = r.border * k;
      ctx.strokeStyle = r.border_color; ctx.lineWidth = b;
      ctx.strokeRect(dx + b / 2, dy + b / 2, dw - b, dh - b);
    }
  }

  // Whole-frame effects (no zoom while dragging a box, so the box stays under the pointer).
  const ranges = keptRanges(ed);
  const tOut = srcToOut(currentSource(), ranges) ?? 0;
  const fx = ed.effects;
  drawScene(out, scene, canvas.width, canvas.height, fx, S.drag ? 1 : zoomAt(fx, tOut, ranges));
  if (!playing()) drawLookThumbs();
  ctx = out;

  // Text.
  S.titleBox = null; S.captionBox = null;
  const ti = ed.title;
  if (ti.enabled && ti.text.trim() && (ti.seconds === null || tOut < ti.seconds || !playing())) {
    S.titleBox = drawText(ctx, k, ti.text.trim().split(/\s+/), Array(999).fill(ti.color),
      { ...ti, shadow: 2 }, ti.y * CH * k);
  }
  const c = ed.captions;
  if (c.enabled) {
    const groups = captionGroups();
    let g = groups.find((gr) => gr[0].start <= tOut && tOut < gr.end);
    if (!g && !playing() && groups.length) g = groups.find((gr) => gr[0].start >= tOut) || groups[groups.length - 1];
    if (g) {
      let wi = 0;
      g.forEach((w, i) => { if (w.start <= tOut) wi = i; });
      const texts = g.map((w) => (c.censor ? w.censored : w.text)).map((t) => (c.uppercase ? t.toUpperCase() : t));
      const colors = g.map((_, i) => (i === wi ? c.highlight : c.color));
      const since = tOut - (c.animation === "bounce" ? g[wi].start : g[0].start);
      const scale = c.animation !== "none" && playing() && since >= 0 && since < 0.09 ? 0.85 + 0.15 * since / 0.09 : 1;
      S.captionBox = drawText(ctx, k, texts, colors, c, c.y * CH * k, scale);
    } else if (!groups.length) {
      S.captionBox = drawText(ctx, k, [c.uppercase ? "CAPTIONS HERE" : "Captions here"], [c.color], c, c.y * CH * k);
    }
  }

  const dur = outDuration(ed);
  if (fx.progress !== "off") {
    const h = PROGRESS_HEIGHT * k, y = fx.progress === "top" ? 0 : canvas.height - h;
    ctx.fillStyle = fx.progress_color;
    ctx.fillRect(0, y, canvas.width * clamp(tOut / dur, 0, 1), h);
  }
  if (fx.fade && playing()) {  // only while playing, so a paused frame at the start is not black
    const d = Math.min(FADE, dur / 4), a = 1 - clamp(Math.min(tOut / d, (dur - tOut) / d), 0, 1);
    if (a > 0) { ctx.fillStyle = `rgba(0,0,0,${a})`; ctx.fillRect(0, 0, canvas.width, canvas.height); }
  }

  // Selection overlay.
  if (!playing() || S.drag) {
    const r = S.ed[S.region];
    if (r) {
      const dx = r.dst.x * CW * k, dy = r.dst.y * CH * k, dw = r.dst.w * CW * k, dh = r.dst.h * CH * k;
      ctx.setLineDash([8, 6]); ctx.lineWidth = 2; ctx.strokeStyle = "#ffe500";
      ctx.strokeRect(dx + 1, dy + 1, dw - 2, dh - 2); ctx.setLineDash([]);
      ctx.fillStyle = "#ffe500";
      const h = HANDLE * k;
      for (const [hx, hy] of [[dx, dy], [dx + dw, dy], [dx, dy + dh], [dx + dw, dy + dh]])
        ctx.fillRect(hx - h / 2, hy - h / 2, h, h);
    }
  }
  drawSource();
  drawTimeline();
  updateTime();
}

function drawSource() {
  const canvas = $("ed-source"), ctx = canvas.getContext("2d"), v = S.video;
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const vw = v?.videoWidth || S.data.source.width, vh = v?.videoHeight || S.data.source.height;
  const scale = Math.min(W / vw, H / vh), fw = vw * scale, fh = vh * scale, ox = (W - fw) / 2, oy = (H - fh) / 2;
  S.sourceFrame = { ox, oy, fw, fh };
  if (v && v.readyState >= 2) ctx.drawImage(v, ox, oy, fw, fh);
  for (const [name, r] of regions()) {
    const on = name === S.region;
    const x = ox + r.src.x * fw, y = oy + r.src.y * fh, w = r.src.w * fw, h = r.src.h * fh;
    ctx.fillStyle = on ? "rgba(0,0,0,.0)" : "rgba(0,0,0,0)";
    ctx.lineWidth = on ? 2 : 1; ctx.strokeStyle = on ? "#ffe500" : "rgba(255,255,255,.5)";
    ctx.strokeRect(x, y, w, h);
    if (on) {
      const c = cropBox(r.src, r.dst, vw, vh);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(255,229,0,.8)";
      ctx.strokeRect(ox + c.x * scale, oy + c.y * scale, c.w * scale, c.h * scale); ctx.setLineDash([]);
      ctx.fillStyle = "#ffe500";
      for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) ctx.fillRect(hx - 5, hy - 5, 10, 10);
    }
    ctx.fillStyle = on ? "#ffe500" : "rgba(255,255,255,.7)"; ctx.font = "600 12px system-ui";
    ctx.fillText(name === "main" ? "Main" : "Facecam", x + 4, y + 14);
  }
}

// --------------------------------------------------------------------------- timeline

function tlView() {
  return { a: S.data.clip.proxy_start, b: S.data.clip.proxy_end };
}

function drawTimeline() {
  const canvas = $("ed-timeline"), ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1, cssW = canvas.clientWidth;
  if (canvas.width !== Math.round(cssW * dpr)) { canvas.width = Math.round(cssW * dpr); canvas.height = 84 * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = cssW, H = 84, { a, b } = tlView(), ed = S.ed;
  const x = (t) => ((t - a) / (b - a)) * W;
  ctx.clearRect(0, 0, W, H);

  // Loudness.
  const env = S.data.envelope, vals = env.values;
  if (vals.length) {
    const lo = -60, hi = Math.max(...vals, -20);
    ctx.fillStyle = "#3a3f4d";
    const bw = Math.max(1, W / vals.length);
    vals.forEach((v, i) => {
      const t = env.start + i * env.hop, hgt = clamp((v - lo) / (hi - lo), 0.02, 1) * (H - 26);
      ctx.fillRect(x(t), H - 8 - hgt, bw - (bw > 2 ? 1 : 0), hgt);
    });
  }
  // Outside the clip.
  ctx.fillStyle = "rgba(14,15,19,.72)";
  ctx.fillRect(0, 0, x(ed.start), H); ctx.fillRect(x(ed.end), 0, W - x(ed.end), H);
  // Cuts.
  ed.cuts.forEach(([c0, c1], i) => {
    ctx.fillStyle = i === S.selCut ? "rgba(255,90,90,.55)" : "rgba(255,90,90,.3)";
    ctx.fillRect(x(c0), 0, x(c1) - x(c0), H);
    ctx.strokeStyle = "#ff5a5a"; ctx.lineWidth = 1;
    ctx.save(); ctx.beginPath(); ctx.rect(x(c0), 0, x(c1) - x(c0), H); ctx.clip();
    ctx.beginPath();
    for (let px = x(c0) - H; px < x(c1); px += 8) { ctx.moveTo(px, H); ctx.lineTo(px + H, 0); }
    ctx.stroke(); ctx.restore();
  });
  // Selection.
  if (S.sel) {
    const s0 = Math.min(S.sel.a, S.sel.b), s1 = Math.max(S.sel.a, S.sel.b);
    ctx.fillStyle = "rgba(90,160,255,.35)"; ctx.fillRect(x(s0), 0, x(s1) - x(s0), H);
  }
  // Trim handles.
  ctx.fillStyle = "#ffe500";
  for (const t of [ed.start, ed.end]) ctx.fillRect(x(t) - 3, 0, 6, H);
  ctx.fillRect(x(ed.start), 0, x(ed.end) - x(ed.start), 3);
  ctx.fillRect(x(ed.start), H - 3, x(ed.end) - x(ed.start), 3);
  // Ticks.
  ctx.fillStyle = "#9299a8"; ctx.font = "11px system-ui";
  const step = (b - a) > 120 ? 30 : (b - a) > 50 ? 10 : 5;
  for (let t = Math.ceil(a / step) * step; t < b; t += step) ctx.fillText(fmtTime(t), x(t) + 3, 12);
  // Playhead.
  ctx.fillStyle = "#fff"; ctx.fillRect(x(currentSource()) - 1, 0, 2, H);
}

function tlTime(e) {
  const r = $("ed-timeline").getBoundingClientRect(), { a, b } = tlView();
  return clamp(a + ((e.clientX - r.left) / r.width) * (b - a), a, b);
}

function bindTimeline() {
  const canvas = $("ed-timeline");
  canvas.onpointerdown = (e) => {
    if (!S.ed) return;
    canvas.setPointerCapture(e.pointerId);
    const t = tlTime(e), r = canvas.getBoundingClientRect(), { a, b } = tlView();
    const px = (tt) => ((tt - a) / (b - a)) * r.width;
    const mx = e.clientX - r.left;
    if (Math.abs(mx - px(S.ed.start)) < 8) S.drag = { kind: "trim", edge: "start" };
    else if (Math.abs(mx - px(S.ed.end)) < 8) S.drag = { kind: "trim", edge: "end" };
    else {
      const ci = S.ed.cuts.findIndex(([c0, c1]) => t >= c0 && t <= c1);
      if (ci >= 0 && !e.shiftKey) { S.selCut = ci; S.sel = null; S.drag = null; draw(); return; }
      S.selCut = -1;
      S.drag = { kind: "select", from: t };
      S.sel = { a: t, b: t };
    }
    if (S.drag?.kind === "trim") checkpoint("trim");
  };
  canvas.onpointermove = (e) => {
    const r = canvas.getBoundingClientRect(), { a, b } = tlView(), t = tlTime(e);
    const px = (tt) => ((tt - a) / (b - a)) * r.width, mx = e.clientX - r.left;
    if (!S.drag) {
      canvas.style.cursor = S.ed && (Math.abs(mx - px(S.ed.start)) < 8 || Math.abs(mx - px(S.ed.end)) < 8) ? "ew-resize" : "crosshair";
      return;
    }
    if (S.drag.kind === "trim") {
      const ed = S.ed;
      if (S.drag.edge === "start") ed.start = +clamp(t, 0, ed.end - 1).toFixed(2);
      else ed.end = +clamp(t, ed.start + 1, S.data.source.duration).toFixed(2);
      ed.cuts = mergeRanges(ed.cuts.map(([c0, c1]) => [Math.max(c0, ed.start), Math.min(c1, ed.end)]));
      seekSource(S.drag.edge === "start" ? ed.start : Math.max(ed.start, ed.end - 0.05));
      changed(false);
    } else if (S.drag.kind === "select") {
      S.sel.b = t; draw();
    }
  };
  canvas.onpointerup = (e) => {
    const d = S.drag; S.drag = null;
    if (!d) return;
    if (d.kind === "trim") { changed(); return; }
    if (d.kind === "select" && Math.abs(S.sel.b - S.sel.a) < 0.15) { S.sel = null; seekSource(tlTime(e)); }
    draw(); renderWords();
  };
}

// --------------------------------------------------------------------------- preview interaction

function canvasPoint(e) {
  const r = $("ed-canvas").getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height, px: (e.clientX - r.left) / r.width * CW };
}

function hitHandle(r, p) {
  const hx = (HANDLE * 1.2) / CW, hy = (HANDLE * 1.2) / CH;
  const corners = { nw: [r.x, r.y], ne: [r.x + r.w, r.y], sw: [r.x, r.y + r.h], se: [r.x + r.w, r.y + r.h] };
  for (const [name, [cx, cy]] of Object.entries(corners)) if (Math.abs(p.x - cx) < hx && Math.abs(p.y - cy) < hy) return name;
  return null;
}
const inside = (r, p) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
function inBox(box, e) {
  if (!box) return false;
  const c = $("ed-canvas"), r = c.getBoundingClientRect();
  const x = (e.clientX - r.left) * (c.width / r.width), y = (e.clientY - r.top) * (c.height / r.height);
  return x >= box.x0 - 10 && x <= box.x1 + 10 && y >= box.y0 - 10 && y <= box.y1 + 10;
}

function snap(v, targets) {
  for (const t of targets) if (Math.abs(v - t) < SNAP) return t;
  return v;
}

/** Move or resize a rect inside 0..1. `aspect` (w/h in normalized units) keeps shape when set. */
function dragRect(orig, mode, dx, dy, aspect = null) {
  let { x, y, w, h } = orig;
  if (mode === "move") {
    x = clamp(snap(x + dx, [0, 1 - w, 0.5 - w / 2]), 0, 1 - w);
    y = clamp(snap(y + dy, [0, 1 - h, 0.5 - h / 2]), 0, 1 - h);
    return { x, y, w, h };
  }
  const min = 0.05;
  let x0 = x, y0 = y, x1 = x + w, y1 = y + h;
  if (mode.includes("w")) x0 = clamp(snap(x0 + dx, [0, 0.5]), 0, x1 - min);
  if (mode.includes("e")) x1 = clamp(snap(x1 + dx, [1, 0.5]), x0 + min, 1);
  if (mode.includes("n")) y0 = clamp(snap(y0 + dy, [0, 0.5]), 0, y1 - min);
  if (mode.includes("s")) y1 = clamp(snap(y1 + dy, [1, 0.5]), y0 + min, 1);
  if (aspect) {  // keep shape: follow the larger change
    const nw = x1 - x0, nh = y1 - y0;
    if (nw / nh > aspect) { const ww = nh * aspect; if (mode.includes("w")) x0 = x1 - ww; else x1 = x0 + ww; }
    else { const hh = nw / aspect; if (mode.includes("n")) y0 = y1 - hh; else y1 = y0 + hh; }
    if (x0 < 0 || y0 < 0 || x1 > 1 || y1 > 1) return orig;
  }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

function bindPreview() {
  const canvas = $("ed-canvas");
  canvas.onpointerdown = (e) => {
    if (!S.ed) return;
    const p = canvasPoint(e);
    canvas.setPointerCapture(e.pointerId);
    const sel = S.ed[S.region];
    let target = null;
    const corner = sel && hitHandle(sel.dst, p);
    if (corner) target = { kind: "region", name: S.region, mode: corner };
    else if (inBox(S.captionBox, e)) target = { kind: "text", path: "captions" };
    else if (inBox(S.titleBox, e)) target = { kind: "text", path: "title" };
    else if (S.ed.facecam && inside(S.ed.facecam.dst, p)) target = { kind: "region", name: "facecam", mode: "move" };
    else if (inside(S.ed.main.dst, p)) target = { kind: "region", name: "main", mode: "move" };
    if (!target) return;
    if (target.kind === "region") selectRegion(target.name);
    checkpoint("drag");
    S.drag = { ...target, start: p, orig: target.kind === "region" ? { ...S.ed[target.name].dst } : S.ed[target.path].y };
  };
  canvas.onpointermove = (e) => {
    const p = canvasPoint(e);
    if (!S.drag || !S.drag.start) {
      if (!S.ed) return;
      const sel = S.ed[S.region];
      const c = sel && hitHandle(sel.dst, p);
      canvas.style.cursor = c ? (c === "nw" || c === "se" ? "nwse-resize" : "nesw-resize")
        : inBox(S.captionBox, e) || inBox(S.titleBox, e) ? "ns-resize"
        : (S.ed.facecam && inside(S.ed.facecam.dst, p)) || inside(S.ed.main.dst, p) ? "move" : "default";
      return;
    }
    const d = S.drag, dx = p.x - d.start.x, dy = p.y - d.start.y;
    if (d.kind === "text") {
      S.ed[d.path].y = +clamp(snap(d.orig + dy, [0.5]), d.path === "title" ? 0.03 : 0.05, 0.95).toFixed(3);
      syncForm();
    } else {
      S.ed[d.name].dst = dragRect(d.orig, d.mode, dx, dy, e.shiftKey ? d.orig.w / d.orig.h : null);
      S.ed.layout = "custom";
      syncLayoutButtons();
    }
    changed(false);
  };
  canvas.onpointerup = () => { if (S.drag?.start) { S.drag = null; changed(); } S.drag = null; };

  const src = $("ed-source");
  const srcPoint = (e) => {
    const r = src.getBoundingClientRect(), f = S.sourceFrame;
    const x = (e.clientX - r.left) * (src.width / r.width), y = (e.clientY - r.top) * (src.height / r.height);
    return { x: (x - f.ox) / f.fw, y: (y - f.oy) / f.fh };
  };
  const srcCorner = (rect, p) => {
    const f = S.sourceFrame, hx = 10 / f.fw, hy = 10 / f.fh;
    const corners = { nw: [rect.x, rect.y], ne: [rect.x + rect.w, rect.y], sw: [rect.x, rect.y + rect.h], se: [rect.x + rect.w, rect.y + rect.h] };
    for (const [n, [cx, cy]] of Object.entries(corners)) if (Math.abs(p.x - cx) < hx && Math.abs(p.y - cy) < hy) return n;
    return null;
  };
  src.onpointerdown = (e) => {
    const r = S.ed?.[S.region];
    if (!r) return;
    const p = srcPoint(e);
    let mode = srcCorner(r.src, p) || (inside(r.src, p) ? "move" : null);
    if (!mode) {  // clicked the other region's box: switch to it
      const other = regions().find(([n, rr]) => n !== S.region && inside(rr.src, p));
      if (other) { selectRegion(other[0]); mode = "move"; } else return;
    }
    src.setPointerCapture(e.pointerId);
    checkpoint("src");
    S.drag = { kind: "src", mode, startSrc: p, orig: { ...S.ed[S.region].src } };
  };
  src.onpointermove = (e) => {
    if (S.drag?.kind !== "src") {
      const r = S.ed?.[S.region];
      if (!r) return;
      const p = srcPoint(e), c = srcCorner(r.src, p);
      src.style.cursor = c ? (c === "nw" || c === "se" ? "nwse-resize" : "nesw-resize") : inside(r.src, p) ? "move" : "default";
      return;
    }
    const p = srcPoint(e), d = S.drag;
    S.ed[S.region].src = dragRect(d.orig, d.mode, p.x - d.startSrc.x, p.y - d.startSrc.y, e.shiftKey ? d.orig.w / d.orig.h : null);
    S.ed.layout = "custom"; syncLayoutButtons();
    changed(false);
  };
  src.onpointerup = () => { if (S.drag?.kind === "src") { S.drag = null; changed(); } };
}

// --------------------------------------------------------------------------- playback

const playing = () => S.video && !S.video.paused;
const currentSource = () => (S.video ? S.data.clip.proxy_start + S.video.currentTime : S.ed?.start ?? 0);

function seekSource(t) {
  if (!S.video) return;
  S.video.currentTime = clamp(t - S.data.clip.proxy_start, 0, S.video.duration || 1e9);
  draw();
}

function tick() {
  S.raf = requestAnimationFrame(tick);
  if (!S.ed || !S.video) return;
  if (playing()) {
    const t = currentSource(), ed = S.ed;
    if (t >= ed.end - 0.02 || t < ed.start - 0.3) {
      if (t >= ed.end - 0.02) { S.video.pause(); seekSource(ed.start); }
      else seekSource(ed.start);
    } else {
      const cut = ed.cuts.find(([a, b]) => t >= a && t < b - 0.02);
      if (cut) seekSource(cut[1]);
    }
    draw();
    highlightWord();
  }
}

function togglePlay() {
  const v = S.video;
  if (!v) return;
  if (v.paused) {
    const t = currentSource();
    if (t < S.ed.start || t >= S.ed.end - 0.05) seekSource(S.ed.start);
    v.play().catch(() => {});
  } else v.pause();
}

function updateTime() {
  const ranges = keptRanges(S.ed);
  const t = srcToOut(currentSource(), ranges);
  $("ed-time").textContent = `${t === null ? "–" : fmtTime(t)} / ${fmtTime(outDuration(S.ed))}`;
  $("ed-play").textContent = playing() ? "❚❚" : "▶";
}

// --------------------------------------------------------------------------- transcript

function renderWords() {
  const box = $("ed-words");
  if (!S.data.words.length) { box.replaceChildren(el("span", { className: "out", textContent: "No speech found in this part of the video." })); return; }
  const ed = S.ed, frag = document.createDocumentFragment();
  S.data.words.forEach(([s, e, text], i) => {
    const mid = (s + e) / 2;
    const cls = mid < ed.start || mid > ed.end ? "out" : ed.cuts.some(([a, b]) => mid >= a && mid < b) ? "cut" : "";
    const span = el("span", { className: cls, textContent: text });
    span.dataset.i = i;
    frag.append(span, " ");
  });
  box.replaceChildren(frag);
  S.activeWord = -1;
  highlightWord(true);
}

function highlightWord(scroll = false) {
  const t = currentSource(), words = S.data.words;
  let i = -1;
  for (let j = 0; j < words.length; j++) { if (words[j][0] <= t) i = j; else break; }
  if (i >= 0 && t > words[i][1] + 0.6) i = -1;
  if (i === S.activeWord) return;
  const box = $("ed-words");
  box.querySelector(".now")?.classList.remove("now");
  S.activeWord = i;
  const span = i >= 0 ? box.querySelector(`[data-i="${i}"]`) : null;
  if (span) {
    span.classList.add("now");
    if (playing() || scroll) {
      const top = span.offsetTop - box.offsetTop;
      if (top < box.scrollTop || top > box.scrollTop + box.clientHeight - 24) box.scrollTop = top - 20;
    }
  }
}

function bindWords() {
  const box = $("ed-words");
  box.onclick = (e) => {
    const sel = window.getSelection();
    if (sel && !sel.isCollapsed) return;
    const span = e.target.closest("[data-i]");
    if (span) { S.sel = null; seekSource(S.data.words[+span.dataset.i][0]); renderWords(); }
  };
  box.onmouseup = () => {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) return;
    const spans = [...box.querySelectorAll("[data-i]")].filter((s) => sel.containsNode(s, true));
    if (!spans.length) return;
    const i0 = +spans[0].dataset.i, i1 = +spans[spans.length - 1].dataset.i, w = S.data.words;
    // Cut from just after the previous word to just before the next, so no stray syllables stay.
    const a = i0 > 0 ? Math.max(w[i0 - 1][1], w[i0][0] - 0.12) : w[i0][0] - 0.12;
    const b = i1 + 1 < w.length ? Math.min(w[i1 + 1][0], w[i1][1] + 0.12) : w[i1][1] + 0.12;
    S.sel = { a, b };
    S.selCut = -1;
    draw();
  };
}

// --------------------------------------------------------------------------- cuts and trim

function cutSelection() {
  if (!S.sel) return hint("Select a part first: drag on the timeline or select words.");
  const a = Math.max(Math.min(S.sel.a, S.sel.b), S.ed.start), b = Math.min(Math.max(S.sel.a, S.sel.b), S.ed.end);
  if (b - a < 0.05) return hint("The selection is outside the clip.");
  const cuts = mergeRanges([...S.ed.cuts, [a, b]]);
  const kept = keptRanges({ ...S.ed, cuts }).reduce((s, [x, y]) => s + y - x, 0);
  if (kept < 1) return hint("That would cut the whole clip.");
  checkpoint("cut");
  S.ed.cuts = cuts; S.sel = null;
  window.getSelection()?.removeAllRanges();
  changed(); renderWords();
}

function keepSelection() {
  if (S.selCut >= 0) { removeCut(); return; }
  if (!S.sel) return hint("Select the cut part you want back.");
  const a = Math.min(S.sel.a, S.sel.b), b = Math.max(S.sel.a, S.sel.b);
  checkpoint("keep");
  S.ed.cuts = subtractRange(S.ed.cuts, a, b); S.sel = null;
  changed(); renderWords();
}

function removeCut() {
  if (S.selCut < 0) return;
  checkpoint("uncut");
  S.ed.cuts.splice(S.selCut, 1); S.selCut = -1;
  changed(); renderWords();
}

function setEdge(edge) {
  const t = +currentSource().toFixed(2), ed = S.ed;
  if (edge === "start" && t > ed.end - 1) return hint("The start must be at least 1 second before the end.");
  if (edge === "end" && t < ed.start + 1) return hint("The end must be at least 1 second after the start.");
  checkpoint("trim");
  ed[edge] = t;
  ed.cuts = mergeRanges(ed.cuts.map(([a, b]) => [Math.max(a, ed.start), Math.min(b, ed.end)]));
  changed(); renderWords();
}

function hint(text) {
  const h = $("ed-tl-hint");
  h.textContent = text; h.classList.add("error");
  clearTimeout(hint.t);
  hint.t = setTimeout(() => { h.textContent = "Drag on the timeline or select words to choose a part. Drag the yellow handles to trim."; h.classList.remove("error"); }, 3000);
}

// --------------------------------------------------------------------------- undo and save

function checkpoint(key) {
  const now = Date.now();
  // Slider drags fire many inputs; one undo step per burst of the same control.
  if (key && S.lastCheckpoint.key === key && now - S.lastCheckpoint.at < 800 && !["drag", "src", "trim", "cut", "keep", "uncut"].includes(key)) {
    S.lastCheckpoint.at = now; return;
  }
  S.lastCheckpoint = { key, at: now };
  S.undo.push(JSON.stringify(S.ed));
  if (S.undo.length > 200) S.undo.shift();
  S.redo = [];
  syncUndo();
}
function undo(back = true) {
  const from = back ? S.undo : S.redo, to = back ? S.redo : S.undo;
  if (!from.length) return;
  to.push(JSON.stringify(S.ed));
  S.ed = JSON.parse(from.pop());
  S.lastCheckpoint = { key: null, at: 0 };
  syncForm(); syncLayoutButtons(); renderWords(); changed(); syncUndo();
}
function syncUndo() { $("ed-undo").disabled = !S.undo.length; $("ed-redo").disabled = !S.redo.length; }

/** Call after any change to S.ed. `persist=false` while a drag is still going. */
function changed(persist = true) {
  S.dirty = true;
  draw();
  if (!persist) return;
  $("ed-save").textContent = "Saving…";
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(save, 500);
  markStale();
}

async function save() {
  clearTimeout(S.saveTimer);
  if (!S.dirty) return S.saving;
  S.dirty = false;
  const body = JSON.parse(JSON.stringify(S.ed));
  const { jobId, n } = S;
  S.saving = api(`/api/jobs/${jobId}/clips/${n}/edit`, { method: "PUT", body })
    .then(() => { if (S.jobId === jobId && S.n === n) { $("ed-save").textContent = "Saved"; $("ed-save").className = "hint"; } })
    .catch((err) => { $("ed-save").textContent = "Not saved: " + err.message; $("ed-save").className = "hint error"; S.dirty = true; throw err; });
  return S.saving;
}

// --------------------------------------------------------------------------- form binding

const get = (obj, path) => path.split(".").reduce((o, k) => o?.[k], obj);
function set(obj, path, value) {
  const keys = path.split("."), last = keys.pop();
  keys.reduce((o, k) => o[k], obj)[last] = value;
}

function syncForm() {
  const ed = S.ed;
  for (const input of document.querySelectorAll("#editor [data-path]")) {
    const v = get(ed, input.dataset.path);
    if (input.type === "checkbox") input.checked = !!v;
    else if (document.activeElement !== input || input.type !== "text") input.value = v ?? "";
  }
  for (const out of document.querySelectorAll("#editor output[data-for]")) {
    const v = get(ed, out.dataset.for);
    out.textContent = out.hasAttribute("data-pct") ? Math.round(v * 100) + "%" : v;
  }
  $("ed-title-time").value = ed.title.seconds === null ? "whole" : String(ed.title.seconds);
  if (![...$("ed-title-time").options].some((o) => o.value === $("ed-title-time").value)) {
    $("ed-title-time").append(el("option", { value: String(ed.title.seconds), textContent: `First ${ed.title.seconds} seconds` }));
    $("ed-title-time").value = String(ed.title.seconds);
  }
  $("ed-facecam-on").checked = !!ed.facecam;
  const r = ed[S.region] || ed.main;
  $("ed-border").value = r.border; $("ed-border-color").value = r.border_color.toLowerCase();
  $("ed-bg-color").disabled = ed.background !== "color";
  $("ed-progress-color").disabled = ed.effects.progress === "off";
  syncLooks();
}

function bindForm() {
  for (const input of document.querySelectorAll("#editor [data-path]")) {
    input.addEventListener("input", () => {
      if (!S.ed) return;
      const path = input.dataset.path;
      let v = input.type === "checkbox" ? input.checked
        : input.type === "range" || input.type === "number" ? +input.value
        : input.type === "color" ? input.value.toUpperCase() : input.value;
      checkpoint(path);
      set(S.ed, path, v);
      syncForm(); changed();
    });
  }
  $("ed-title-time").onchange = () => {
    checkpoint("title.seconds");
    const v = $("ed-title-time").value;
    S.ed.title.seconds = v === "whole" ? null : +v;
    changed();
  };
  $("ed-border").oninput = () => {
    const r = S.ed[S.region]; if (!r) return;
    checkpoint("border-" + S.region); r.border = +$("ed-border").value; changed();
  };
  $("ed-border-color").oninput = () => {
    const r = S.ed[S.region]; if (!r) return;
    checkpoint("bordercolor-" + S.region); r.border_color = $("ed-border-color").value.toUpperCase(); changed();
  };
  $("ed-facecam-on").onchange = async () => {
    if ($("ed-facecam-on").checked) {
      const regs = await api(`/api/jobs/${S.jobId}/clips/${S.n}/layout?layout=facecam_pip`);
      checkpoint("facecam");
      S.ed.facecam = regs.facecam; S.ed.layout = "custom";
      selectRegion("facecam");
    } else {
      checkpoint("facecam");
      S.ed.facecam = null; S.ed.layout = "custom";
      selectRegion("main");
    }
    syncLayoutButtons(); changed();
  };
  for (const b of document.querySelectorAll("#ed-presets [data-layout]")) {
    b.onclick = async () => {
      const layout = b.dataset.layout;
      const regs = await api(`/api/jobs/${S.jobId}/clips/${S.n}/layout?layout=${layout}`);
      checkpoint("layout");
      Object.assign(S.ed, { layout, main: regs.main, facecam: regs.facecam });
      if (layout === "facecam_top") S.ed.captions.y = 0.44;
      else if (layout === "facecam_bottom") S.ed.captions.y = 0.56;
      selectRegion(regs.facecam && S.region === "facecam" ? "facecam" : "main");
      syncLayoutButtons(); syncForm(); changed();
    };
  }
  for (const b of document.querySelectorAll("#ed-region-pick [data-region]")) {
    b.onclick = () => {
      if (b.dataset.region === "facecam" && !S.ed.facecam) { $("ed-facecam-on").click(); return; }
      selectRegion(b.dataset.region);
    };
  }
  for (const t of document.querySelectorAll("#editor .tabs [data-tab]")) {
    t.onclick = () => {
      for (const x of document.querySelectorAll("#editor .tabs [data-tab]")) x.classList.toggle("on", x === t);
      for (const p of document.querySelectorAll("#editor .tab")) p.hidden = p.dataset.tab !== t.dataset.tab;
      if (t.dataset.tab === "styles") loadPresets();
    };
  }
  // Ready-made caption looks.
  const looks = [
    ["Classic", { color: "#FFFFFF", highlight: "#FFE500", outline_color: "#000000", outline: 7, shadow: 3, font: "Montserrat Black", uppercase: true }],
    ["Green pop", { color: "#FFFFFF", highlight: "#39FF14", outline_color: "#000000", outline: 8, shadow: 0, font: "Montserrat Black", uppercase: true }],
    ["Hormozi", { color: "#FFFFFF", highlight: "#FF2D2D", outline_color: "#000000", outline: 9, shadow: 4, font: "Montserrat Black", uppercase: true }],
    ["Clean", { color: "#FFFFFF", highlight: "#FFFFFF", outline_color: "#000000", outline: 4, shadow: 2, font: "Montserrat SemiBold", uppercase: false }],
    ["Neon", { color: "#00F0FF", highlight: "#FF00E5", outline_color: "#10002B", outline: 6, shadow: 0, font: "Montserrat ExtraBold", uppercase: true }],
    ["Gold", { color: "#FFD54A", highlight: "#FFFFFF", outline_color: "#2B1A00", outline: 7, shadow: 3, font: "Montserrat Black", uppercase: true }],
  ];
  $("ed-caption-looks").replaceChildren(...looks.map(([name, look]) => {
    const b = el("button", { type: "button", textContent: name.toUpperCase() });
    b.style.color = look.color; b.style.webkitTextStroke = `1px ${look.outline_color}`;
    b.onclick = () => { checkpoint("look"); Object.assign(S.ed.captions, look); syncForm(); changed(); };
    return b;
  }));
}

function selectRegion(name) {
  S.region = S.ed[name] ? name : "main";
  for (const b of document.querySelectorAll("#ed-region-pick [data-region]")) b.classList.toggle("on", b.dataset.region === S.region);
  syncForm(); draw();
}
function syncLayoutButtons() {
  for (const b of document.querySelectorAll("#ed-presets [data-layout]")) b.classList.toggle("on", b.dataset.layout === S.ed.layout);
}

async function loadFonts() {
  if (S.fontsLoaded) return;
  S.fontsLoaded = true;
  let fonts = [];
  try { fonts = await api("/api/fonts"); } catch {}
  const preferred = fonts.filter((f) => /montserrat|bebas|anton|impact|oswald|poppins|inter|roboto|komika|bangers|liberation sans|nimbus sans|dejavu sans|cantarell/i.test(f));
  const rest = fonts.filter((f) => !preferred.includes(f));
  for (const select of document.querySelectorAll("#editor .font-select")) {
    const groups = [["Good for captions", preferred], ["All fonts", rest]].filter(([, l]) => l.length);
    select.replaceChildren(...groups.map(([label, list]) =>
      el("optgroup", { label }, list.map((f) => el("option", { value: f, textContent: f })))));
  }
}
function ensureFontOption(value) {
  for (const select of document.querySelectorAll("#editor .font-select"))
    if (![...select.options].some((o) => o.value === value)) select.prepend(el("option", { value, textContent: value }));
}

// --------------------------------------------------------------------------- styles / presets

function currentStyle() {
  const ed = S.ed;
  const { text, ...title } = ed.title;
  return { captions: ed.captions, title, effects: ed.effects, layout: ed.layout, background: ed.background,
           background_color: ed.background_color, main: ed.main, facecam: ed.facecam };
}

async function loadPresets() {
  let list = [];
  try { list = await api("/api/presets"); } catch {}
  $("ed-preset-list").replaceChildren(...(list.length ? list.map((p) => {
    const apply = el("button", { type: "button", textContent: "Apply" });
    apply.onclick = async () => {
      await save().catch(() => {});
      const ed = await api(`/api/jobs/${S.jobId}/clips/${S.n}/apply-preset`, { method: "POST", body: p });
      checkpoint("preset"); S.ed = ed;
      syncForm(); syncLayoutButtons(); selectRegion(S.region); changed();
      styleStatus(`Applied "${p.name}".`);
    };
    const del = el("button", { type: "button", textContent: "Delete" });
    del.onclick = async () => { await api(`/api/presets/${encodeURIComponent(p.name)}`, { method: "DELETE" }); loadPresets(); };
    return el("li", {}, [el("span", { textContent: p.name }), apply, del]);
  }) : [el("li", {}, el("span", { className: "hint", textContent: "No saved styles yet." }))]));
}
function styleStatus(text) { $("ed-style-status").textContent = text; }

function bindStyles() {
  $("ed-preset-save").onclick = async () => {
    const name = $("ed-preset-name").value.trim();
    if (!name) return styleStatus("Give the style a name first.");
    await api("/api/presets", { method: "POST", body: { name, style: currentStyle() } });
    $("ed-preset-name").value = ""; styleStatus(`Saved "${name}".`); loadPresets();
  };
  $("ed-apply-all").onclick = async () => {
    const parts = [...document.querySelectorAll("#editor [data-part]")].filter((c) => c.checked).map((c) => c.dataset.part);
    if (!parts.length) return styleStatus("Pick what to copy.");
    await save();
    const res = await api(`/api/jobs/${S.jobId}/apply-style`, { method: "POST", body: { source: S.n, parts } });
    styleStatus(`Copied to ${res.changed.length} other clip${res.changed.length === 1 ? "" : "s"}. Export them from the home screen or here.`);
  };
}

// --------------------------------------------------------------------------- export

function markStale() {
  const st = $("ed-render-state");
  if (!st.dataset.busy) st.textContent = S.data.clip.rendered_at ? "Changed since export" : "";
}

async function exportClip() {
  try { await save(); } catch { return; }
  await api(`/api/jobs/${S.jobId}/clips/${S.n}/render`, { method: "POST" });
  pollRender();
}

function pollRender() {
  clearInterval(S.renderPoll);
  const { jobId, n } = S, st = $("ed-render-state"), btn = $("ed-render");
  const check = async () => {
    let job;
    try { job = await api(`/api/jobs/${jobId}`); } catch { return; }
    if (S.jobId !== jobId || S.n !== n) return;
    const r = job.renders?.[n];
    if (!r) return;
    if (r.status === "queued" || r.status === "running") {
      st.dataset.busy = "1"; btn.disabled = true;
      st.textContent = r.status === "queued" ? "Waiting for the exporter…" : `Exporting ${Math.round(r.progress * 100)}%`;
      return;
    }
    clearInterval(S.renderPoll);
    delete st.dataset.busy; btn.disabled = false;
    const clip = job.result.clips.find((c) => c.n === n);
    if (clip) S.data.clip = { ...S.data.clip, rendered_at: clip.rendered_at };
    if (r.status === "failed") { st.textContent = "Export failed: " + r.message; st.className = "hint error"; return; }
    st.className = "hint";
    st.replaceChildren("Exported · ", el("a", { href: `/media/${jobId}/${clip.file}?v=${clip.rendered_at}`, target: "_blank", textContent: "watch" }),
      " · ", el("a", { href: `/media/${jobId}/${clip.file}?download=1`, textContent: "download" }));
  };
  check();
  S.renderPoll = setInterval(check, 1000);
}

// --------------------------------------------------------------------------- open / close

function onKey(e) {
  if ($("editor").hidden) return;
  const typing = e.target.matches("input[type=text], input[type=number], select, textarea");
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    if (typing && e.target.type === "text") return;
    e.preventDefault(); undo(!e.shiftKey); return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); undo(false); return; }
  if (typing) return;
  const k = e.key;
  if (k === " ") { e.preventDefault(); togglePlay(); }
  else if (k === "ArrowLeft" || k === "ArrowRight") {
    e.preventDefault();
    const step = (e.shiftKey ? 5 : e.altKey ? 1 / 30 : 1) * (k === "ArrowLeft" ? -1 : 1);
    seekSource(currentSource() + step); highlightWord(true);
  }
  else if (k === "i" || k === "I") setEdge("start");
  else if (k === "o" || k === "O") setEdge("end");
  else if (k === "x" || k === "X") cutSelection();
  else if (k === "Delete" || k === "Backspace") { if (S.selCut >= 0) { e.preventDefault(); removeCut(); } }
  else if (k === "Escape") { if (S.sel || S.selCut >= 0) { S.sel = null; S.selCut = -1; draw(); } else closeEditor(); }
}

let bound = false;
function bindOnce() {
  if (bound) return;
  bound = true;
  bindForm(); bindPreview(); bindTimeline(); bindWords(); bindStyles();
  $("ed-close").onclick = closeEditor;
  $("ed-play").onclick = togglePlay;
  $("ed-mute").onclick = () => { if (S.video) { S.video.muted = !S.video.muted; $("ed-mute").textContent = S.video.muted ? "🔇" : "🔊"; } };
  $("ed-undo").onclick = () => undo(true);
  $("ed-redo").onclick = () => undo(false);
  $("ed-in").onclick = () => setEdge("start");
  $("ed-out").onclick = () => setEdge("end");
  $("ed-cut").onclick = cutSelection;
  $("ed-keep").onclick = keepSelection;
  $("ed-render").onclick = exportClip;
  $("ed-reset").onclick = async () => {
    if (!confirm("Undo all edits to this clip and go back to the suggested version?")) return;
    clearTimeout(S.saveTimer); S.dirty = false;
    const ed = await api(`/api/jobs/${S.jobId}/clips/${S.n}/reset`, { method: "POST" });
    checkpoint("reset"); S.ed = ed;
    syncForm(); syncLayoutButtons(); selectRegion("main"); renderWords(); draw();
    $("ed-save").textContent = "Reset"; markStale();
  };
  $("ed-prev").onclick = () => switchClip(-1);
  $("ed-next").onclick = () => switchClip(1);
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", () => S.ed && draw());
  window.addEventListener("beforeunload", (e) => { if (S.dirty) { save(); e.preventDefault(); } });
}

async function switchClip(delta) {
  const n = S.n + delta;
  if (n < 1 || n > S.data.clip_count) return;
  try { await save(); } catch { return; }
  openEditor(S.jobId, n);
}

export async function openEditor(jobId, n) {
  bindOnce();
  clearInterval(S.renderPoll);
  S.video?.pause();
  $("home").hidden = true;
  $("editor").hidden = false;
  $("ed-save").textContent = "Loading…"; $("ed-save").className = "hint";
  $("ed-render-state").textContent = ""; $("ed-render").disabled = false;
  delete $("ed-render-state").dataset.busy;
  await loadFonts();
  let data;
  try { data = await api(`/api/jobs/${jobId}/clips/${n}/editor`); }
  catch (err) { $("ed-save").textContent = err.message; $("ed-save").className = "hint error"; return; }
  Object.assign(S, { jobId, n, data, ed: data.edit, undo: [], redo: [], sel: null, selCut: -1, dirty: false,
                     wordsCache: { key: "" }, lastCheckpoint: { key: null, at: 0 } });
  ensureFontOption(S.ed.captions.font); ensureFontOption(S.ed.title.font);
  defineLooks(data.looks); buildLooks();
  $("ed-which").textContent = `Clip ${n} of ${data.clip_count}`;
  $("ed-prev").disabled = n <= 1; $("ed-next").disabled = n >= data.clip_count;
  $("ed-save").textContent = "";

  const canvas = $("ed-canvas");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(540 * dpr); canvas.height = Math.round(960 * dpr);

  if (S.video) { S.video.removeAttribute("src"); S.video.load(); }
  const v = document.createElement("video");
  v.src = data.proxy; v.preload = "auto"; v.playsInline = true; v.crossOrigin = "anonymous";
  v.muted = $("ed-mute").textContent === "🔇";
  v.addEventListener("loadeddata", () => { seekSource(S.ed.start); });
  v.addEventListener("seeked", () => draw());
  v.addEventListener("pause", () => draw());
  S.video = v;

  selectRegion(S.ed.facecam && S.ed.layout.startsWith("facecam") ? "facecam" : "main");
  syncForm(); syncLayoutButtons(); syncUndo(); renderWords(); draw(); markStale();
  if (data.render && (data.render.status === "queued" || data.render.status === "running")) pollRender();
  if (!S.raf) tick();
  if (document.fonts) document.fonts.load(cssFont(S.ed.captions.font, 40)).then(() => draw()).catch(() => {});
}

async function closeEditor() {
  try { await save(); } catch { if (!confirm("The last change was not saved. Leave anyway?")) return; }
  S.video?.pause();
  clearInterval(S.renderPoll);
  $("editor").hidden = true;
  $("home").hidden = false;
  window.dispatchEvent(new Event("clipper:editor-closed"));
}
