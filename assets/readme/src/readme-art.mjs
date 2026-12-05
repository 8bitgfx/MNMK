// MNMK (Make No Mistake Kernel) — Drip README Art & Brand Renderer (2x Retina PNGs via headless Chrome)
// Built following 8bitgfx/drip (`drip-readme/reference/art.md`, `drip-logo`, `drip-readme/reference/visuals.md`)
// Muse: Massimo Vignelli / Josef Müller-Brockmann (Swiss grid precision + flat matte ink + Signal Vermilion #E03E1A)
//
// Usage:
//   node assets/readme/src/readme-art.mjs
// Outputs:
//   assets/brand/wordmark-light.png, assets/brand/wordmark-dark.png
//   assets/readme/hero.png, assets/readme/bento-light.png, assets/readme/bento-dark.png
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

// Signature Vignelli geometric mark: orthogonal tree-leaf grid cells transitioning across a single flat vermilion kernel arc
const signatureMarkSvg = (size, inkColor, gridStroke) => `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="${size}" height="${size}">
  <!-- 3x3 orthogonal tree-partition grid (left/upper cells represent GBDT leaves) -->
  <rect x="20" y="20" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>
  <rect x="96" y="20" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>
  <rect x="172" y="20" width="64" height="64" rx="4" fill="${inkColor}" fill-opacity="0.10" stroke="${gridStroke}" stroke-width="6"/>

  <rect x="20" y="96" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>
  <rect x="96" y="96" width="64" height="64" rx="4" fill="${inkColor}" fill-opacity="0.14" stroke="${inkColor}" stroke-width="6"/>
  <rect x="172" y="96" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>

  <rect x="20" y="172" width="64" height="64" rx="4" fill="${inkColor}" fill-opacity="0.10" stroke="${gridStroke}" stroke-width="6"/>
  <rect x="96" y="172" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>
  <rect x="172" y="172" width="64" height="64" rx="4" fill="none" stroke="${gridStroke}" stroke-width="6"/>

  <!-- Flat vermilion smooth kernel arc cutting cleanly through the leaf partition -->
  <path d="M 32 224 C 66 218, 92 162, 128 128 C 164 94, 190 42, 226 34"
        fill="none" stroke="${TOKENS.accent}" stroke-width="18" stroke-linecap="round"/>
  <!-- Focal Newton query node -->
  <circle cx="128" cy="128" r="16" fill="${TOKENS.accent}"/>
  <circle cx="128" cy="128" r="6" fill="${inkColor === '#FFFFFF' ? '#111214' : '#FFFFFF'}"/>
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

// ---------- 1. Wordmark (Light & Dark, transparent ground, flat ink + vermilion mark) ----------
function wordmark(theme) {
  const isDark = theme === "dark";
  const ink = isDark ? "#F4F3EF" : "#111214";
  const gridStroke = isDark ? "#434652" : "#C5C2B8";
  const w = 320, h = 76;
  const css = `.wm{display:flex;align-items:center;justify-content:center;gap:16px;height:${h}px;padding:0 8px}
    .wm-text{font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:48px;letter-spacing:-.04em;line-height:1;color:${ink}}`;
  const body = `<div class="wm">${signatureMarkSvg(52, ink, gridStroke)}<span class="wm-text">MNMK</span></div>`;
  return { outDir: OUT_BRAND, name: `wordmark-${theme}`, w, h, html: doc(w, TOKENS[theme], css, body) };
}

// ---------- 2. Hero Banner (830x340 at 2x, matte carbon ground -> works on both themes, <=5 words, zero chips) ----------
function hero() {
  const H = 340;
  const t = TOKENS.dark;
  const css = `
    .h{position:relative;height:${H}px;border-radius:24px;background:${TOKENS.ground};overflow:hidden;padding:54px 48px}
    .h h1{font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:68px;line-height:.93;letter-spacing:-.045em;color:#F4F3EF;max-width:8.5ch}
    .h h1 span{color:${TOKENS.accent}}
    .tag{position:absolute;left:48px;bottom:38px;font-size:13.5px;letter-spacing:-.005em;color:#8E9099}
    .art{position:absolute;right:44px;top:36px;width:268px;height:268px}
  `;
  const body = `<div class="h">
    <h1>Smooth the <span>tree</span> leaves.</h1>
    <div class="tag">Make No Mistake Kernel · Closed-form local Newton for LightGBM, CatBoost &amp; XGBoost</div>
    <div class="art">${signatureMarkSvg(268, "#FFFFFF", "#2D303A")}</div>
  </div>`;
  return { outDir: OUT_README, name: "hero", w: W, h: H, html: doc(W, t, css, body) };
}

// ---------- 3. Bento Grid (Light + Dark, 3 cols, 5 diverse tiles, 1 accent 2-col hero tile) ----------
function bento(theme) {
  const t = TOKENS[theme];
  const H = 504;
  const isDark = theme === "dark";
  const barTrack = "rgba(255,255,255,0.22)";
  const css = `
    .grid{grid-template-rows:236px 256px}
    /* Tile 1: Accent bar comparison */
    .bars{position:absolute;left:24px;right:24px;bottom:22px;display:flex;flex-direction:column;gap:11px}
    .brow{display:grid;grid-template-columns:138px 1fr 78px;align-items:center;gap:12px}
    .blbl{font-size:12.5px;font-weight:600;color:rgba(255,255,255,0.92)}
    .btrack{height:10px;border-radius:5px;background:${barTrack};overflow:hidden}
    .bfill{height:100%;border-radius:5px;background:#FFFFFF}
    .bval{font-size:12.5px;font-weight:600;color:#FFFFFF;text-align:right}
    /* Tile 2: Giant real stat */
    .stat{position:absolute;left:24px;bottom:20px;display:flex;align-items:baseline;gap:8px}
    .stat .big{font-size:78px;color:${t.ink}}
    .stat .sub{font-size:15px;font-weight:600;color:${TOKENS.accent}}
    /* Tile 3: Library chips */
    .row{position:absolute;left:24px;right:18px;bottom:24px;display:flex;flex-wrap:wrap;gap:8px}
    /* Tile 4: Gate diagram */
    .gate{position:absolute;left:24px;right:24px;bottom:22px;display:flex;flex-direction:column;gap:8px}
    .gnode{display:flex;align-items:center;justify-content:space-between;padding:10px 12px;border-radius:12px;background:${t.chip};box-shadow:inset 0 0 0 1px ${t.chipLine};font-size:12px}
    .gnode.pass{box-shadow:inset 0 0 0 1.5px ${TOKENS.accent}}
    .gtag{font-weight:600;color:${t.ink}}
    .gout{color:${t.ink2}}
    .gnode.pass .gout{color:${TOKENS.accent};font-weight:600}
    /* Tile 5: Formula specimen */
    .eqbox{position:absolute;left:24px;right:24px;bottom:22px;padding:14px 14px;border-radius:14px;background:${t.soft};box-shadow:inset 0 0 0 1px ${t.line}}
    .eqmain{font-size:12.5px;font-weight:600;color:${t.ink};line-height:1.55}
    .eqsub{margin-top:8px;font-size:11px;color:${t.ink2};display:flex;justify-content:space-between;border-top:1px solid ${t.line};padding-top:8px}
  `;

  const body = `<div class="grid">
    <!-- Tile 1 (2-col Accent Hero Tile): Real CatBoost & LightGBM LogLoss drops -->
    <div class="t c2 accent">
      <div class="cap" style="max-width:44ch"><b>Up to &minus;10% LogLoss on CatBoost.</b> Closed-form local Newton, zero neural net, zero GPU.</div>
      <div class="bars">
        <div class="brow">
          <span class="blbl mono">sylvine · CatBoost</span>
          <div class="btrack"><div class="bfill" style="width:100%"></div></div>
          <span class="bval mono">&minus;10.0%</span>
        </div>
        <div class="brow">
          <span class="blbl mono">kin8nm · LightGBM</span>
          <div class="btrack"><div class="bfill" style="width:98%"></div></div>
          <span class="bval mono">&minus;9.8%</span>
        </div>
        <div class="brow">
          <span class="blbl mono">kin8nm · CatBoost</span>
          <div class="btrack"><div class="bfill" style="width:63%"></div></div>
          <span class="bval mono">&minus;6.3%</span>
        </div>
        <div class="brow">
          <span class="blbl mono">Phoneme · CatBoost</span>
          <div class="btrack"><div class="bfill" style="width:50%"></div></div>
          <span class="bval mono">&minus;5.0%</span>
        </div>
      </div>
    </div>

    <!-- Tile 2 (Stat): Zero losses across all 8 unseen sets -->
    <div class="t">
      <div class="cap"><b>Zero losses.</b> Across 8 unseen OpenML sets.</div>
      <div class="stat"><span class="big">0<span style="color:${t.ink2};font-size:52px">/8</span></span><span class="sub mono">3W · 5T</span></div>
    </div>

    <!-- Tile 3 (Object / Chips): Model-agnostic GBDT support -->
    <div class="t">
      <div class="cap"><b>Any GBDT.</b> Plugs onto fitted leaf indices.</div>
      <div class="row">
        <span class="chip">LightGBM</span>
        <span class="chip">CatBoost</span>
        <span class="chip">XGBoost</span>
        <span class="chip mono" style="font-size:12px">CPU only</span>
      </div>
    </div>

    <!-- Tile 4 (Diagram): Diebold-Mariano safety gate -->
    <div class="t">
      <div class="cap"><b>Make No Mistake.</b> DM gate shuts off on noise.</div>
      <div class="gate">
        <div class="gnode pass"><span class="gtag mono">p &lt; 0.05</span><span class="gout mono">&sigma;(m<sub>0</sub> + r)</span></div>
        <div class="gnode"><span class="gtag mono">p &ge; 0.05</span><span class="gout mono">no-op (0/5 FP)</span></div>
      </div>
    </div>

    <!-- Tile 5 (Formula Specimen): Exact Newton + JL retrieval -->
    <div class="t">
      <div class="cap"><b>One Newton step.</b> No SGD, no GPU training.</div>
      <div class="eqbox">
        <div class="eqmain mono">r(x) = &Sigma;w<sub>i</sub>(y<sub>i</sub>&minus;p<sub>0i</sub>)<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;/ (&Sigma;w<sub>i</sub>h<sub>i</sub> + &lambda;)</div>
        <div class="eqsub mono"><span>96-d JL leaves</span><span>K<sub>tree</sub> + D<sub>a</sub>&sup2;</span></div>
      </div>
    </div>
  </div>`;

  return { outDir: OUT_README, name: `bento-${theme}`, w: W, h: H, html: doc(W, t, css, body) };
}

// ---------- 4. GitHub Social Preview (1280x640, 1x exact PNG for Settings -> Social preview) ----------
function socialPreview() {
  const w = 1280, h = 640;
  const t = TOKENS.dark;
  const css = `
    .sp{position:relative;width:${w}px;height:${h}px;background:${TOKENS.ground};padding:86px 92px;overflow:hidden}
    .sp-top{display:flex;align-items:center;gap:14px}
    .sp-brand{font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:28px;letter-spacing:-.02em;color:#F4F3EF}
    .sp-sub{font-size:16px;color:#8E9099}
    .sp h1{margin-top:44px;font-family:"${TOKENS.display}",sans-serif;font-weight:700;font-size:94px;line-height:.92;letter-spacing:-.045em;color:#F4F3EF;max-width:8.5ch}
    .sp h1 span{color:${TOKENS.accent}}
    .sp-foot{position:absolute;left:92px;bottom:68px;font-size:20px;color:#9A9891}
    .sp-art{position:absolute;right:86px;top:116px;width:408px;height:408px}
  `;
  const body = `<div class="sp">
    <div class="sp-top">
      <span class="sp-brand">MNMK</span>
      <span class="sp-sub mono">· Make No Mistake Kernel</span>
    </div>
    <h1>Smooth the <span>tree</span> leaves.</h1>
    <div class="sp-foot">Closed-form Tree-Kernel Local-Newton for LightGBM, CatBoost &amp; XGBoost</div>
    <div class="sp-art">${signatureMarkSvg(408, "#FFFFFF", "#2D303A")}</div>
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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "mnmk-drip-"));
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
  hero(),
  bento("light"),
  bento("dark"),
  socialPreview(),
];
for (const job of jobs) shoot(job);
try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {}
