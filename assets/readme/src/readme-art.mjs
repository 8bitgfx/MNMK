// Residual Memory Adapter (RMA) — Drip README Art & Brand Renderer (2x Retina PNGs via headless Chrome)
// Built following 8bitgfx/drip (`drip-readme/reference/art.md`, `drip-logo`, `drip-readme/reference/visuals.md`)
// Muse: Massimo Vignelli / Josef Müller-Brockmann (Swiss grid precision + flat matte ink + Signal Vermilion #E03E1A)
//
// Usage:
//   node assets/readme/src/readme-art.mjs
// Outputs:
//   assets/brand/wordmark-light.png, assets/brand/wordmark-dark.png
//   assets/readme/bento-light.png, assets/readme/bento-dark.png
//   assets/readme/social-preview.png (1280x640 for GitHub Settings -> Social preview)

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const OUT_README = path.resolve(here, "..");             // assets/readme/
const OUT_BRAND = path.resolve(here, "../../brand");     // assets/brand/
const W = 830;                                           // GitHub README column width, rendered at 2x

const TOKENS = {
  accent: "#E03E1A",          // Signal Vermilion — flat, surgical, Swiss editorial
  onAccent: "#FFFFFF",
  ground: "#111214",          // Matte carbon — works cleanly on both light & dark GitHub pages
  fonts: "family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600",
  display: "Space Grotesk",
  text: "Inter",
  mono: "JetBrains Mono",
  light: {
    tile: "#F4F3EF",          // Warm archival paper
    line: "#E3E1DA",
    ink: "#111214",
    ink2: "#62605A",
    chip: "#FFFFFF",
    chipLine: "#DDDAD2",
    soft: "#EAE8E1",
  },
  dark: {
    tile: "#17181C",
    line: "#272930",
    ink: "#F4F3EF",
    ink2: "#9A9891",
    chip: "#22242A",
    chipLine: "#31343D",
    soft: "#1F2127",
  },
};

// Signature mark: the frozen base curve (thin, neutral) stays as it is; the vermilion
// corrected curve departs from it only where remembered residuals (dots) give evidence, then rejoins.
const signatureMarkSvg = (size, inkColor, baseStroke) => `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="${size}" height="${size}">
  <path d="M 20 196 C 70 188, 104 150, 128 128 C 152 106, 186 70, 236 60"
        fill="none" stroke="${baseStroke}" stroke-width="10" stroke-linecap="round"/>
  <path d="M 20 196 C 62 190, 84 176, 100 150 C 116 124, 112 62, 150 58 C 184 54, 200 64, 236 60"
        fill="none" stroke="${TOKENS.accent}" stroke-width="16" stroke-linecap="round"/>
  <circle cx="104" cy="88" r="11" fill="${inkColor}"/>
  <circle cx="134" cy="50" r="11" fill="${inkColor}"/>
  <circle cx="160" cy="38" r="11" fill="${inkColor}"/>
</svg>`;

const doc = (width, t, css, body) => `<!doctype html><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?${TOKENS.fonts}&display=block" rel="stylesheet">
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{background:transparent}
  body{width:${width}px;font:15px/1.4 "${TOKENS.text}",system-ui,sans-serif;color:${t.ink};-webkit-font-smoothing:antialiased}
  .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
  .t{position:relative;background:${t.tile};border-radius:22px;box-shadow:inset 0 0 0 1px ${t.line};overflow:hidden;padding:24px 24px 0}
  .c2{grid-column:span 2}
  .cap{font-size:16.5px;line-height:1.35;letter-spacing:-.015em;color:${t.ink2};max-width:30ch}
  .cap b{color:${t.ink};font-weight:600}
  .accent{background:${TOKENS.accent};box-shadow:none}
  .accent .cap{color:rgba(255,255,255,.82)}
  .accent .cap b{color:#FFFFFF}
  .big{font-family:"${TOKENS.display}",sans-serif;font-weight:700;letter-spacing:-.045em;line-height:.88;white-space:nowrap}
  .mono{font-family:"${TOKENS.mono}",monospace}
  .chip{display:inline-flex;align-items:center;height:33px;padding:0 13px;border-radius:16.5px;background:${t.chip};box-shadow:inset 0 0 0 1px ${t.chipLine};font-size:13px;font-weight:500;white-space:nowrap;color:${t.ink}}
  ${css}
</style>${body}`;

// ---------- 1. Wordmark (Light & Dark, transparent ground) ----------
function wordmark(theme) {
  const isDark = theme === "dark";
  const ink = isDark ? "#F4F3EF" : "#111214";
  const base = isDark ? "#4A4D59" : "#C5C2B8";
  const w = 560, h = 84;
  const css = `.wm{display:flex;align-items:center;justify-content:center;gap:16px;height:${h}px;padding:0 8px}
    .wm-text{font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:38px;letter-spacing:-.035em;line-height:1;color:${ink};white-space:nowrap}`;
  const body = `<div class="wm">${signatureMarkSvg(60, ink, base)}<span class="wm-text">Residual Memory Adapter</span></div>`;
  return { outDir: OUT_BRAND, name: `wordmark-${theme}`, w, h, html: doc(w, TOKENS[theme], css, body) };
}

// ---------- 2. Bento (Light + Dark): every number is from docs/PAPER_OUTLINE_ONLINE_MNMK.md (v0.3.0) ----------
// Drift column: mean LogLoss change vs frozen over the 7 drifting Suite A streams.
// Calm column: mean LogLoss change vs frozen on the 2 zero-drift controls (house_16H, nomao).
const PARETO = [
  { name: "Residual Memory Adapter", drift: -41.7, calm: -0.8, ours: true },
  { name: "River ARF", drift: -36.2, calm: +57.9 },
  { name: "LGBM.refit", drift: -34.1, calm: +21.2 },
  { name: "Global recalibration", drift: -29.9, calm: +0.4 },
];
const pct = (v) => `${v > 0 ? "+" : "&minus;"}${Math.abs(v).toFixed(1)}%`;

function bento(theme) {
  const t = TOKENS[theme];
  const H = 520;
  const css = `
    .grid{grid-template-rows:252px 256px}
    .bars{position:absolute;left:24px;right:24px;bottom:22px;display:flex;flex-direction:column;gap:10px}
    .bhead,.brow{display:grid;grid-template-columns:176px 1fr 64px 64px;align-items:center;gap:12px}
    .bhead span{font-size:11px;font-weight:600;letter-spacing:.02em;color:rgba(255,255,255,.7);text-align:right}
    .bhead span:first-child{text-align:left}
    .blbl{font-size:12.5px;font-weight:600;color:rgba(255,255,255,.88);white-space:nowrap}
    .brow.ours .blbl{color:#FFFFFF}
    .btrack{height:10px;border-radius:5px;background:rgba(255,255,255,.2);overflow:hidden}
    .bfill{height:100%;border-radius:5px;background:rgba(255,255,255,.62)}
    .brow.ours .bfill{background:#FFFFFF}
    .bval{font-size:12.5px;font-weight:600;color:#FFFFFF;text-align:right}
    .bad{color:#FFD8CC;text-decoration:underline;text-decoration-thickness:1.5px;text-underline-offset:3px}
    .stat{position:absolute;left:24px;bottom:20px;display:flex;align-items:baseline;gap:8px}
    .stat .big{font-size:78px;color:${t.ink}}
    .stat .sub{font-size:14px;font-weight:600;color:${TOKENS.accent}}
    .ops{position:absolute;left:24px;right:24px;bottom:22px;display:flex;flex-direction:column;gap:8px}
    .op{display:flex;align-items:center;justify-content:space-between;padding:10px 12px;border-radius:12px;background:${t.chip};box-shadow:inset 0 0 0 1px ${t.chipLine};font-size:12px}
    .op b{color:${t.ink};font-weight:600}
    .op span{color:${t.ink2}}
    .split{position:absolute;left:24px;right:24px;bottom:24px}
    .sbar{display:flex;height:34px;border-radius:10px;overflow:hidden;box-shadow:inset 0 0 0 1px ${t.line}}
    .sg{background:${t.ink};color:${t.tile};display:flex;align-items:center;padding-left:10px;font-size:12px;font-weight:600}
    .sl{background:${TOKENS.accent};color:#FFFFFF;display:flex;align-items:center;padding-left:10px;font-size:12px;font-weight:600}
    .slegend{margin-top:9px;font-size:11.5px;color:${t.ink2};display:flex;justify-content:space-between}
    .row{position:absolute;left:24px;right:18px;bottom:24px;display:flex;flex-wrap:wrap;gap:8px}
  `;
  const maxDrift = Math.max(...PARETO.map((p) => Math.abs(p.drift)));
  const rows = PARETO.map((p) => `
        <div class="brow${p.ours ? " ours" : ""}">
          <span class="blbl">${p.name}</span>
          <div class="btrack"><div class="bfill" style="width:${(Math.abs(p.drift) / maxDrift) * 100}%"></div></div>
          <span class="bval mono">${pct(p.drift)}</span>
          <span class="bval mono${p.calm > 1 ? " bad" : ""}">${pct(p.calm)}</span>
        </div>`).join("");

  const body = `<div class="grid">
    <div class="t c2 accent">
      <div class="cap" style="max-width:52ch"><b>Recovers the most from drift, and does no harm when there is none.</b> Mean LogLoss change vs the frozen model.</div>
      <div class="bars">
        <div class="bhead"><span>&nbsp;</span><span style="text-align:left">drift recovery</span><span>7 drift</span><span>2 calm</span></div>
        ${rows}
      </div>
    </div>

    <div class="t">
      <div class="cap"><b>7 of 7</b> real temporal regression streams won.</div>
      <div class="stat"><span class="big">7<span style="color:${t.ink2};font-size:52px">/7</span></span><span class="sub mono">&minus;49.6% best</span></div>
    </div>

    <div class="t">
      <div class="cap"><b>The base model is never touched.</b> Undo is exact.</div>
      <div class="ops">
        <div class="op mono"><b>disable()</b><span>exact frozen model</span></div>
        <div class="op mono"><b>evict(ids)</b><span>exact unlearning</span></div>
      </div>
    </div>

    <div class="t">
      <div class="cap"><b>Two scales.</b> Global recalibration does most of the work; local memory adds the rest.</div>
      <div class="split">
        <div class="sbar"><div class="sg mono" style="width:70%">global ~70%</div><div class="sl mono" style="width:30%">local</div></div>
        <div class="slegend mono"><span>share of the gain</span><span>9 streams</span></div>
      </div>
    </div>

    <div class="t">
      <div class="cap"><b>Any GBDT, on CPU.</b> 0.24&ndash;0.60 ms per row.</div>
      <div class="row">
        <span class="chip">LightGBM</span>
        <span class="chip">CatBoost</span>
        <span class="chip">XGBoost</span>
        <span class="chip mono" style="font-size:12px">no retraining</span>
      </div>
    </div>
  </div>`;

  return { outDir: OUT_README, name: `bento-${theme}`, w: W, h: H, html: doc(W, t, css, body) };
}

// ---------- 3. GitHub Social Preview (1280x640) ----------
function socialPreview() {
  const w = 1280, h = 640;
  const t = TOKENS.dark;
  const css = `
    .sp{position:relative;width:${w}px;height:${h}px;background:${TOKENS.ground};padding:86px 92px;overflow:hidden}
    .sp-top{display:flex;align-items:center;gap:14px}
    .sp-brand{font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:28px;letter-spacing:-.02em;color:#F4F3EF}
    .sp-sub{font-size:16px;color:#8E9099}
    .sp h1{margin-top:44px;font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:88px;line-height:.94;letter-spacing:-.045em;color:#F4F3EF;max-width:9ch}
    .sp h1 span{color:${TOKENS.accent}}
    .sp-foot{position:absolute;left:92px;bottom:68px;font-size:20px;color:#9A9891}
    .sp-art{position:absolute;right:86px;top:116px;width:408px;height:408px}
  `;
  const body = `<div class="sp">
    <div class="sp-top">
      <span class="sp-brand">Residual Memory Adapter</span>
      <span class="sp-sub mono">· RMA</span>
    </div>
    <h1>Fix drift. <span>Keep</span> the model.</h1>
    <div class="sp-foot">A removable adapter for frozen LightGBM, CatBoost &amp; XGBoost models</div>
    <div class="sp-art">${signatureMarkSvg(408, "#F4F3EF", "#3A3D48")}</div>
  </div>`;
  return { outDir: OUT_README, name: "social-preview", w, h, scale: 1, html: doc(w, t, css, body) };
}

// ---------- Render via headless Chrome / Edge ----------
const CHROME = [
  process.env.DRIP_CHROME,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
].find((p) => p && fs.existsSync(p));
if (!CHROME) throw new Error("Chrome or Edge is needed (or set DRIP_CHROME).");

const env = { ...process.env };
for (const k of Object.keys(env)) if (k.toUpperCase() === "__COMPAT_LAYER") delete env[k];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "rma-drip-"));
function shoot({ outDir, name, w, h, scale = 2, html }) {
  fs.mkdirSync(outDir, { recursive: true });
  const page = path.join(tmp, `${name}.html`);
  const file = path.join(outDir, `${name}.png`);
  fs.writeFileSync(page, html, "utf8");
  fs.rmSync(file, { force: true });
  execFileSync(
    CHROME,
    [
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      "--no-first-run",
      `--user-data-dir=${fs.mkdtempSync(path.join(tmp, "p-"))}`,
      "--default-background-color=00000000",
      `--force-device-scale-factor=${scale}`,
      `--window-size=${w},${h}`,
      "--virtual-time-budget=12000",
      `--screenshot=${file}`,
      pathToFileURL(page).href,
    ],
    { stdio: "ignore", windowsHide: true, env }
  );
  for (let i = 0; i < 50 && !fs.existsSync(file); i++) {
    execFileSync(process.execPath, ["-e", "setTimeout(()=>{},200)"]);
  }
  if (!fs.existsSync(file)) throw new Error(`No screenshot written for ${name}`);
  const kb = (fs.statSync(file).size / 1024).toFixed(1);
  console.log(`wrote ${path.relative(process.cwd(), file)} (${kb} KB)`);
}

const jobs = [
  wordmark("light"),
  wordmark("dark"),
  bento("light"),
  bento("dark"),
  socialPreview(),
];
for (const job of jobs) shoot(job);
try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {}
