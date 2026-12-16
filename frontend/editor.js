const CAP = 700, STEP = 0.85, MARGIN = 150;
const $ = (id) => document.getElementById(id);
const state = { data: null, ink: "#1d1d1f", bg: "#ffffff", font: null, cat: null };

// Glyph paths are y-down with the baseline at y=0.
function layoutSvg(text, glyphs, settings, colours, fontFace) {
  const lines = text.split("\n"), step = 1000 * settings.lineHeight * STEP;
  const gap = settings.letterSpacing * CAP;
  let body = "", maxW = 0;
  lines.forEach((line, i) => {
    let x = 0;
    for (const ch of line) {
      const g = glyphs[ch];
      if (!g) { x += 300; continue; }
      body += `<path transform="translate(${x.toFixed(1)} ${(CAP + i * step).toFixed(1)})" d="${g.path}"/>`;
      x += g.advance + gap;
    }
    maxW = Math.max(maxW, x);
  });
  const w = maxW + 2 * MARGIN, h = (lines.length - 1) * step + 1000 + MARGIN;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-MARGIN} ${-MARGIN} ${w.toFixed(0)} ${h.toFixed(0)}" width="${w.toFixed(0)}" height="${h.toFixed(0)}">` +
    `<rect x="${-MARGIN}" y="${-MARGIN}" width="100%" height="100%" fill="${colours.bg}"/><g fill="${colours.ink}">${body}</g></svg>`;
}

// Text rendered in one of the similar (real) fonts; the font is embedded so SVG/PNG exports are self-contained.
const fontB64 = {};
async function fontData(file) {
  fontB64[file] ??= fetch("/fonts/" + file).then((r) => r.arrayBuffer()).then((buf) => {
    let bin = ""; new Uint8Array(buf).forEach((b) => (bin += String.fromCharCode(b)));
    return btoa(bin);
  });
  return fontB64[file];
}

async function fontSvg(text, font, colours) {
  const b64 = await fontData(font.file);
  const lines = text.split("\n"), size = 200, w = 2400, h = lines.length * size * 1.3 + 100;
  const tspans = lines.map((l, i) => `<tspan x="50" y="${150 + i * size * 1.3}">${l.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</tspan>`).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}"><style>@font-face{font-family:F;src:url(data:font/ttf;base64,${b64})}</style>` +
    `<rect width="100%" height="100%" fill="${colours.bg}"/><text font-family="F" font-size="${size}" fill="${colours.ink}">${tspans}</text></svg>`;
}

function exportPng(svg) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.width; c.height = img.height;
      c.getContext("2d").drawImage(img, 0, 0);
      c.toBlob((b) => (b ? res(b) : rej(new Error("png failed"))), "image/png");
    };
    img.onerror = () => rej(new Error("svg failed to load"));
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  });
}

async function currentSvg(font = state.font) {
  const colours = { ink: state.ink, bg: state.bg }, text = $("text").value || " ";
  if (font) return fontSvg(text, font, colours);
  return layoutSvg(text, state.data.glyphs, state.data.settings, colours);
}

let renderId = 0;
// font: preview override (hover); newest call wins so slow font loads never overwrite a later render.
async function render(font = state.font) {
  if (!state.data) return;
  updateSamples();
  const id = ++renderId, svg = await currentSvg(font);
  if (id === renderId) $("preview").innerHTML = svg;
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function renderSide(d) {
  $("palette").innerHTML = "";
  d.palette?.forEach((p) => [p.light, p.hex, p.dark].forEach((hex) => {
    const s = document.createElement("div");
    s.className = "sw"; s.style.background = hex; s.title = hex;
    s.onclick = (e) => {
      if (e.ctrlKey) navigator.clipboard?.writeText(hex);
      else if (e.shiftKey) state.bg = hex; else state.ink = hex;
      render();
    };
    $("palette").append(s);
  }));
  const st = d.settings;
  $("settings").innerHTML = st ? Object.entries(st).map(([k, v]) => `<dt>${k}</dt><dd>${(+v).toFixed(2)}</dd>`).join("") : "";
  $("borrowed").textContent = d.borrowedFrom || "";
  $("legend").innerHTML = "";
  if (d.glyphs) for (const [ch, g] of Object.entries(d.glyphs)) {
    const cell = document.createElement("div");
    cell.className = "cell " + g.source; cell.title = `${ch} (${g.source})`;
    cell.innerHTML = layoutSvg(ch, d.glyphs, { lineHeight: 1.2, letterSpacing: 0 }, { ink: "#1d1d1f", bg: "none" });
    $("legend").append(cell);
  }
  const cats = Object.keys(d.similar || {});
  state.cat = state.cat && cats.includes(state.cat) ? state.cat : cats[0];
  $("cats").innerHTML = "";
  cats.forEach((c) => {
    const b = document.createElement("button");
    b.textContent = c; b.className = c === state.cat ? "on" : "";
    b.onclick = () => { state.cat = c; renderSide(d); };
    $("cats").append(b);
  });
  // @font-face for every similar font so each card can show the user's text in it
  const ff = $("ff") || document.head.appendChild(Object.assign(document.createElement("style"), { id: "ff" }));
  ff.textContent = Object.values(d.similar || {}).flat()
    .map((f) => `@font-face{font-family:"${f.file}";src:url(/fonts/${f.file})}`).join("");
  $("fonts").innerHTML = "";
  (d.similar?.[state.cat] || []).forEach((f) => {
    const card = document.createElement("div");
    card.className = "card" + (state.font?.file === f.file ? " on" : "");
    card.innerHTML = `<div class="meta"><b></b><span>${(f.score * 100).toFixed(0)}% match</span></div><div class="sample" style="font-family:'${f.file}'"></div>`;
    card.querySelector("b").textContent = f.name;
    card.onclick = () => { state.font = f; renderSide(d); render(); };
    card.onmouseenter = () => render(f);
    card.onmouseleave = () => render();
    fontData(f.file);  // warm the cache so hover preview is instant
    $("fonts").append(card);
  });
  updateSamples();
  modeTabs();
}

function updateSamples() {
  const t = ($("text").value.split("\n")[0] || "Aa").slice(0, 28);
  document.querySelectorAll("#fonts .sample").forEach((el) => {
    el.textContent = t; el.style.color = state.ink; el.style.background = state.bg;
  });
}

function modeTabs() {
  const box = $("fontmode"); box.innerHTML = "";
  const opts = [["Generated from image", null]];
  if (state.font) opts.push([state.font.name, state.font]);
  opts.forEach(([label, f]) => {
    if (f === null && !state.data.glyphs) return;
    const b = document.createElement("button");
    b.textContent = label; b.className = state.font === f ? "on" : "";
    b.onclick = () => { state.font = f; modeTabs(); renderSide(state.data); render(); };
    box.append(b);
  });
}

$("file").onchange = async (e) => {
  const file = e.target.files[0]; if (!file) return;
  const status = $("status"); status.className = ""; status.textContent = "Analysing…";
  const fd = new FormData(); fd.append("image", file);
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd }), d = await r.json();
    state.font = null; state.data = d; state.cat = null;
    if (!r.ok) {
      status.className = "error";
      status.textContent = d.error === "too_few_letters"
        ? "Couldn't read enough letters. Try a cleaner, high-contrast image. Here are similar fonts anyway."
        : { too_large: "File is over 10 MB.", not_an_image: "That file isn't a PNG or JPG image." }[d.error] || "Something went wrong.";
      if (!d.similar) return;
      state.font = Object.values(d.similar)[0][0];
    } else status.textContent = "";
    $("work").hidden = false; renderSide(d); render();
  } catch (err) { status.className = "error"; status.textContent = "Upload failed: " + err.message; }
};
$("text").oninput = () => render();
$("export-svg").onclick = async () => download(new Blob([await currentSvg()], { type: "image/svg+xml" }), "text.svg");
$("export-png").onclick = async () => download(await exportPng(await currentSvg()), "text.png");
