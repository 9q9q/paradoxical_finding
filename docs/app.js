const DATA_URL = "./assets/slca_jfb_lam0.4/stc.json?v=8";
const MATCH_URL = "./assets/slca_jfb_lam0.4/match.json?v=5";
const CRF_URL = "./assets/slca_jfb_lam0.4/crf.json?v=12";
const INFER_URL = "./assets/slca_jfb_lam0.4/infer.json?v=13";
const ASSET_VERSION = 13;
const C1_LABEL = "c₁";
const C2_LABEL = "c₂";
const PATCH = 20;
const SPIN_HZ = 0.36;
const SPECTRUM_CSS_HEIGHT = 122;
const BUILD_MS = 1400;
const HOLD_MS = 1600;
const MATCH_OPENING_MS = 650;
const MATCH_VISIBLE_MS = 420;
const MATCH_HIDDEN_MS = 12;
const CRF_HEIGHT = 306;
const CRF_SMALL_HEIGHT = 188;
const INFER_STEP_MS = 20;
const INFER_TRACE_HEIGHT = 112;
const INFER_CRF_HEIGHT = 92;
const INFER_BAR_COUNT = 24;
let stcSpinPaused = false;
let stcSpinPausedAt = null;
let stcSpinPausedTotal = 0;

const unitsRoot = document.getElementById("units");
const matchRoot = document.getElementById("match");
const inferRoot = document.getElementById("infer");
function gray(value, limit) {
  const scaled = Math.max(-1, Math.min(1, value / (limit || 1)));
  return Math.round(255 * (0.5 + 0.5 * scaled));
}

function drawPatch(canvas, pixels, limit) {
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(PATCH, PATCH);
  for (let i = 0; i < PATCH * PATCH; i += 1) {
    const tone = gray(pixels[i], limit);
    const offset = i * 4;
    image.data[offset] = tone;
    image.data[offset + 1] = tone;
    image.data[offset + 2] = tone;
    image.data[offset + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

function spinMap(first, second, phase) {
  const cosine = Math.cos(phase);
  const sine = Math.sin(phase);
  const out = new Array(first.length);
  for (let i = 0; i < first.length; i += 1) {
    out[i] = first[i] * cosine + second[i] * sine;
  }
  return out;
}

function unitLimit(unit) {
  let limit = unit.mapLimit || 0;
  const maps = [unit.dictFirst, unit.dictSecond, ...unit.stc];
  for (const map of maps) {
    for (const value of map) {
      limit = Math.max(limit, Math.abs(value));
    }
  }
  return limit || 1;
}

function sizeSpectrum(canvas) {
  const cssWidth = Math.max(canvas.clientWidth || 220, 1);
  const cssHeight = SPECTRUM_CSS_HEIGHT;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = `${cssHeight}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssWidth, height: cssHeight };
}

function yTicks(lo, hi) {
  const span = hi - lo || 1;
  const raw = span / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10]
    .map((n) => n * mag)
    .reduce((best, candidate) =>
      Math.abs(candidate - raw) < Math.abs(best - raw) ? candidate : best
    );
  const start = Math.ceil((lo + 1e-9) / step) * step;
  const ticks = [];
  for (let value = start; value <= hi + 1e-9; value += step) {
    ticks.push(Number(value.toFixed(6)));
  }
  return ticks;
}

function drawSpectrum(canvas, unit, showLabels) {
  const { ctx, width, height } = sizeSpectrum(canvas);
  const pad = { left: 28, right: 8, top: 28, bottom: 20 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const n = unit.evals.length;
  const values = unit.evals.concat(unit.hi, unit.lo);
  const yMax = Math.max(...values);
  const yPad = 0.08 * (yMax || 1);
  const lo = 0;
  const hi = yMax + yPad;
  const slot = plotW / n;
  const xOf = (rank) => pad.left + (rank - 0.5) * slot;
  const yOf = (value) => pad.top + ((hi - value) / (hi - lo)) * plotH;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d0d0d0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + plotH);
  ctx.lineTo(pad.left + plotW, pad.top + plotH);
  ctx.stroke();

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of yTicks(lo, hi)) {
    const y = yOf(tick);
    ctx.strokeStyle = "#d0d0d0";
    ctx.beginPath();
    ctx.moveTo(pad.left - 3, y);
    ctx.lineTo(pad.left, y);
    ctx.stroke();
    ctx.fillText(String(tick), pad.left - 5, y);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  const barW = Math.max(1, slot * 0.7);
  const base = yOf(0);
  unit.evals.forEach((value, index) => {
    const top = index < 2;
    ctx.fillStyle = top ? "#1a1a1a" : "#b4b4b4";
    const y = yOf(value);
    ctx.fillRect(xOf(index + 1) - barW / 2, Math.min(y, base), barW, Math.abs(base - y));
  });

  ctx.strokeStyle = "#c43c3c";
  ctx.setLineDash([3, 3]);
  for (const band of [unit.hi, unit.lo]) {
    ctx.beginPath();
    band.forEach((value, index) => {
      const x = xOf(index + 1);
      const y = yOf(Math.max(0, value));
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);

  if (showLabels) {
    ctx.font = "10px Arial, Helvetica, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const sigLabel = "significant eigenvalues";
    ctx.fillStyle = "#1a1a1a";
    const sigLabelWidth = ctx.measureText(sigLabel).width;
    ctx.fillRect(width - pad.right - sigLabelWidth - 11, 4, 6, 8);
    ctx.fillText(sigLabel, width - pad.right, 8);

    const bandLabel = "shuffled ± 10 SD";
    ctx.fillStyle = "#c43c3c";
    const bandLabelWidth = ctx.measureText(bandLabel).width;
    const bandLineRight = width - pad.right - bandLabelWidth - 4;
    ctx.strokeStyle = "#c43c3c";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(bandLineRight - 16, 18);
    ctx.lineTo(bandLineRight, 18);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(bandLabel, width - pad.right, 18);

    ctx.fillStyle = "#666";
    ctx.font = "10px Arial, Helvetica, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("rank", pad.left + plotW / 2, height - 5);
    ctx.textAlign = "left";
  }
}

function makeCanvas(width, height, className) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  if (className) canvas.className = className;
  return canvas;
}

function formatLimit(limit) {
  return limit.toFixed(2);
}

function makeColorbar(limit) {
  const wrap = document.createElement("div");
  wrap.className = "colorbar";
  const hi = document.createElement("div");
  hi.className = "colorbar-label";
  hi.textContent = formatLimit(limit);
  const bar = document.createElement("div");
  bar.className = "colorbar-bar";
  const lo = document.createElement("div");
  lo.className = "colorbar-label";
  lo.textContent = `-${formatLimit(limit)}`;
  wrap.appendChild(hi);
  wrap.appendChild(bar);
  wrap.appendChild(lo);
  return wrap;
}

function renderUnits(data) {
  unitsRoot.innerHTML = "";
  return data.units.map((unit, index) => {
    const cell = document.createElement("article");
    const title = document.createElement("p");
    title.className = "unit-id";
    title.textContent = `unit ${unit.id}`;
    cell.appendChild(title);

    const pairRow = document.createElement("div");
    pairRow.className = "pair-row";
    const maps = document.createElement("div");
    maps.className = "maps";
    const dictCanvas = makeCanvas(PATCH, PATCH);
    const stcCanvas = makeCanvas(PATCH, PATCH);
    const dictWrap = document.createElement("div");
    dictWrap.className = "map";
    dictWrap.appendChild(dictCanvas);
    const dictLabel = document.createElement("div");
    dictLabel.className = "map-label";
    dictLabel.textContent = "SC basis function";
    dictWrap.appendChild(dictLabel);

    const stcWrap = document.createElement("div");
    stcWrap.className = "map stc-map";
    stcWrap.appendChild(stcCanvas);
    const stcLabel = document.createElement("div");
    stcLabel.className = "map-label";
    stcLabel.textContent = "significant eigenvectors";
    stcWrap.appendChild(stcLabel);

    maps.appendChild(dictWrap);
    maps.appendChild(stcWrap);
    pairRow.appendChild(maps);
    const limit = unitLimit(unit);
    pairRow.appendChild(makeColorbar(limit));
    cell.appendChild(pairRow);

    const spectrum = makeCanvas(220, SPECTRUM_CSS_HEIGHT, "spectrum");
    cell.appendChild(spectrum);

    unitsRoot.appendChild(cell);
    drawSpectrum(spectrum, unit, index === 0);
    return {
      unit,
      limit,
      dictCanvas,
      stcCanvas,
      spectrum,
    };
  });
}

function syncColorbars() {
  for (const row of document.querySelectorAll(".pair-row")) {
    const map = row.querySelector(".map canvas");
    const bar = row.querySelector(".colorbar-bar");
    if (map && bar) bar.style.height = `${map.clientHeight}px`;
  }
  const galleryCanvas = document.querySelector(".match-gallery-natural canvas");
  const galleryBar = document.querySelector(".match-gallery .match-colorbar .colorbar-bar");
  const galleryWrap = document.querySelector(".match-gallery .match-colorbar");
  if (galleryCanvas && galleryBar && galleryWrap) {
    galleryBar.style.height = `${galleryCanvas.clientHeight}px`;
    galleryWrap.style.height = `${galleryCanvas.clientHeight}px`;
  }
}

function drawFrame(views, phase) {
  for (const view of views) {
    const dict = spinMap(view.unit.dictFirst, view.unit.dictSecond, phase);
    const stc = spinMap(view.unit.stc[0], view.unit.stc[1], phase);
    drawPatch(view.dictCanvas, dict, view.limit);
    drawPatch(view.stcCanvas, stc, view.limit);
  }
}

function rms(pixels) {
  let sum = 0;
  for (const value of pixels) sum += value * value;
  return Math.sqrt(sum / pixels.length);
}

function patchNorm(pixels) {
  let sum = 0;
  for (const value of pixels) sum += value * value;
  return Math.sqrt(sum);
}

function setPairCaption(el, pixels, stc1, stc2) {
  el.innerHTML =
    `${C1_LABEL}=${formatStat(contrast(pixels, stc1))}, ${C2_LABEL}=${formatStat(contrast(pixels, stc2))}` +
    `<br>global norm ${patchNorm(pixels).toFixed(1)}`;
}

function contrast(pixels, feature) {
  let sum = 0;
  for (let i = 0; i < pixels.length; i += 1) sum += pixels[i] * feature[i];
  return sum / PATCH;
}

function lockedPart(unit, c1, c2) {
  const out = new Array(unit.stc1.length);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = PATCH * (c1 * unit.stc1[i] + c2 * unit.stc2[i]);
  }
  return out;
}

function mix(start, end, alpha) {
  const out = new Array(start.length);
  for (let i = 0; i < start.length; i += 1) {
    out[i] = start[i] + alpha * (end[i] - start[i]);
  }
  return out;
}

function mapLimit(maps) {
  let limit = 0;
  for (const map of maps) {
    for (const value of map) limit = Math.max(limit, Math.abs(value));
  }
  return limit || 1;
}

function formatStat(value) {
  const rounded = Number(value.toFixed(3));
  return (rounded === 0 ? 0 : rounded).toFixed(3);
}

function makeMap(label, withStats) {
  const wrap = document.createElement("div");
  wrap.className = label.includes("eigenvector") ? "map stc-map" : "map";
  const canvas = makeCanvas(PATCH, PATCH);
  wrap.appendChild(canvas);
  const caption = document.createElement("div");
  caption.className = "map-label";
  caption.innerHTML = label.replace(/\n/g, "<br>");
  wrap.appendChild(caption);
  let stats = null;
  if (withStats) {
    stats = document.createElement("p");
    stats.className = "pair-stats";
    wrap.appendChild(stats);
  }
  return { wrap, canvas, stats };
}

function renderStimuli(data) {
  stimRoot.innerHTML = "";
  return data.units.map((unit) => {
    const cell = document.createElement("article");
    const title = document.createElement("p");
    title.className = "unit-id";
    title.textContent = `unit ${unit.id}`;
    cell.appendChild(title);

    const maps = document.createElement("div");
    maps.className = "stim-maps";
    const eigenPair = document.createElement("div");
    eigenPair.className = "eigen-pair";
    const stc1 = makeMap("significant\neigenvector 1", false);
    const stc2 = makeMap("significant\neigenvector 2", false);
    const natural = makeMap("natural", true);
    const random = makeMap("random", true);
    eigenPair.appendChild(stc1.wrap);
    eigenPair.appendChild(stc2.wrap);
    maps.appendChild(eigenPair);
    maps.appendChild(natural.wrap);
    maps.appendChild(random.wrap);
    cell.appendChild(maps);
    stimRoot.appendChild(cell);

    const stcLimit = mapLimit([unit.stc1, unit.stc2]);
    drawPatch(stc1.canvas, unit.stc1, stcLimit);
    drawPatch(stc2.canvas, unit.stc2, stcLimit);
    return { unit, natural, random };
  });
}

function drawStimuli(views, naturalPatches, pairIndex, alpha) {
  const natural = naturalPatches[pairIndex];
  for (const view of views) {
    const partner = view.unit.partners[pairIndex];
    const c1 = view.unit.c1[pairIndex];
    const c2 = view.unit.c2[pairIndex];
    const shown = mix(lockedPart(view.unit, c1, c2), partner, alpha);
    const limit = mapLimit([natural, partner, shown]);
    drawPatch(view.natural.canvas, natural, limit);
    drawPatch(view.random.canvas, shown, limit);
    view.natural.stats.innerHTML =
      `${C1_LABEL} ${formatStat(contrast(natural, view.unit.stc1))}<br>` +
      `${C2_LABEL} ${formatStat(contrast(natural, view.unit.stc2))}<br>` +
      `RMS ${formatStat(rms(natural))}`;
    view.random.stats.innerHTML =
      `${C1_LABEL} ${formatStat(contrast(shown, view.unit.stc1))}<br>` +
      `${C2_LABEL} ${formatStat(contrast(shown, view.unit.stc2))}<br>` +
      `RMS ${formatStat(rms(shown))}`;
  }
}

function makeMatchMap(label, yellow, pairTone) {
  const wrap = document.createElement("div");
  wrap.className = yellow ? "match-map stc-map" : "match-map";
  const canvas = makeCanvas(PATCH, PATCH);
  wrap.appendChild(canvas);
  if (label) {
    const caption = document.createElement("div");
    caption.className = pairTone ? `map-label map-label-${pairTone}` : "map-label";
    caption.innerHTML = label.replace(/\n/g, "<br>");
    wrap.appendChild(caption);
  }
  return { wrap, canvas };
}

function takeStepCopy(letter) {
  return document.getElementById(`copy-2${letter}`);
}

function placeStepCopy(stepRoot) {
  const copy = stepRoot.querySelector(":scope > .section-copy");
  if (!copy) return;
  const head = stepRoot.querySelector(":scope > .match-step-head, :scope > .match-56-head, :scope > h2");
  if (head) head.after(copy);
}

function addMatchStep(title) {
  const step = document.createElement("div");
  step.className = "match-step";
  const letter = title.trim().charAt(0);
  if (letter >= "a" && letter <= "g") step.id = `section-2${letter}`;
  const heading = document.createElement("h2");
  heading.textContent = title;
  step.appendChild(heading);
  const copy = takeStepCopy(letter);
  if (copy) step.appendChild(copy);
  const row = document.createElement("div");
  row.className = "match-row";
  step.appendChild(row);
  matchRoot.appendChild(step);
  return row;
}

function shownIndices(count) {
  const last = count - 1;
  const indices = [];
  for (let i = 0; i < Math.min(7, count); i += 1) indices.push(i);
  if (last >= 7) indices.push(last);
  return indices;
}

function makeContrastAxis(values) {
  const wrap = document.createElement("div");
  wrap.className = "contrast-axis";
  const line = document.createElement("div");
  line.className = "contrast-axis-line";
  wrap.appendChild(line);
  values.forEach((value) => {
    const mark = document.createElement("div");
    mark.className = "contrast-axis-mark";
    mark.dataset.contrast = String(value);
    const label = document.createElement("span");
    label.textContent = formatStat(value);
    mark.appendChild(label);
    wrap.appendChild(mark);
  });
  const zero = document.createElement("div");
  zero.className = "contrast-axis-zero";
  const zeroLabel = document.createElement("span");
  zeroLabel.textContent = "0";
  zero.appendChild(zeroLabel);
  wrap.appendChild(zero);
  const axisLabel = document.createElement("div");
  axisLabel.className = "contrast-axis-label";
  axisLabel.textContent = C1_LABEL;
  wrap.appendChild(axisLabel);
  return wrap;
}

function axisCenters(axis, row) {
  const maps = [...row.querySelectorAll("canvas")];
  const axisBox = axis.getBoundingClientRect();
  return maps.map((map) => {
    const box = map.getBoundingClientRect();
    return box.left + box.width / 2 - axisBox.left;
  });
}

function contrastX(values, centers, contrast) {
  if (contrast <= values[0]) {
    if (values.length === 1 || contrast === values[0]) return centers[0];
    const t = (contrast - values[0]) / (values[1] - values[0]);
    return centers[0] + t * (centers[1] - centers[0]);
  }
  const last = values.length - 1;
  if (contrast >= values[last]) {
    if (contrast === values[last]) return centers[last];
    const t = (contrast - values[last - 1]) / (values[last] - values[last - 1]);
    return centers[last - 1] + t * (centers[last] - centers[last - 1]);
  }
  for (let i = 0; i < last; i += 1) {
    if (contrast >= values[i] && contrast <= values[i + 1]) {
      const t = (contrast - values[i]) / (values[i + 1] - values[i] || 1);
      return centers[i] + t * (centers[i + 1] - centers[i]);
    }
  }
  return centers[0];
}

function fitGalleryForCrf(axis, row, crf) {
  const gallery = row.parentElement;
  const noiseRow = gallery.querySelector(".match-gallery-noise");
  row.style.paddingLeft = "0px";
  row.style.paddingRight = "0px";
  if (noiseRow) {
    noiseRow.style.paddingLeft = "0px";
    noiseRow.style.paddingRight = "0px";
  }
  if (!crf) return;
  const centers = axisCenters(axis, row);
  const values = [...axis.querySelectorAll(".contrast-axis-mark")].map((mark) =>
    Number(mark.dataset.contrast)
  );
  const xs = finitePoints(crf.natural)
    .concat(finitePoints(crf.matched))
    .map((point) => contrastX(values, centers, point.x));
  const axisWidth = axis.getBoundingClientRect().width;
  const padLeft = Math.max(0, Math.ceil(44 - Math.min(...xs)));
  const padRight = Math.max(0, Math.ceil(Math.max(...xs) - (axisWidth - 16)));
  row.style.paddingLeft = `${padLeft}px`;
  row.style.paddingRight = `${padRight}px`;
  if (noiseRow) {
    noiseRow.style.paddingLeft = `${padLeft}px`;
    noiseRow.style.paddingRight = `${padRight}px`;
  }
}

function placeContrastAxis(axis, row, crf) {
  const centers = axisCenters(axis, row);
  const axisBox = axis.getBoundingClientRect();
  const line = axis.querySelector(".contrast-axis-line");
  const marks = [...axis.querySelectorAll(".contrast-axis-mark")];
  const values = marks.map((mark) => Number(mark.dataset.contrast));
  marks.forEach((mark, index) => {
    mark.style.left = `${centers[index]}px`;
  });
  let left = centers[0];
  let right = centers[centers.length - 1];
  if (crf) {
    const xs = finitePoints(crf.natural)
      .concat(finitePoints(crf.matched))
      .map((point) => contrastX(values, centers, point.x));
    left = Math.min(left, ...xs);
    right = Math.max(right, ...xs);
  }
  line.style.left = `${left}px`;
  line.style.right = `${axisBox.width - right}px`;
  const zero = axis.querySelector(".contrast-axis-zero");
  zero.style.left = `${contrastX(values, centers, 0)}px`;
}

function makeEllipsis() {
  const gap = document.createElement("div");
  gap.className = "match-ellipsis";
  gap.textContent = "…";
  return gap;
}

function makeWeight(index, value, peak) {
  const wrap = document.createElement("div");
  wrap.className = "match-weight";
  wrap.dataset.index = String(index);
  const plot = document.createElement("div");
  plot.className = "stem-plot";
  const zero = document.createElement("div");
  zero.className = "stem-zero";
  const stem = document.createElement("div");
  stem.className = "stem-mark";
  const half = 46;
  const maxStem = 32;
  const height = Math.max(1, Math.round((Math.abs(value) / (peak || 1)) * maxStem));
  const label = document.createElement("div");
  label.className = "stem-value";
  label.textContent = formatStat(value);
  if (value >= 0) {
    stem.style.bottom = `${half}px`;
    stem.style.height = `${height}px`;
    label.style.bottom = `${half + height + 2}px`;
  } else {
    stem.style.top = `${half}px`;
    stem.style.height = `${height}px`;
    label.style.top = `${half + height + 2}px`;
  }
  plot.appendChild(zero);
  plot.appendChild(stem);
  plot.appendChild(label);
  wrap.appendChild(plot);
  const caption = document.createElement("div");
  caption.className = "map-label";
  caption.textContent = index < 2 ? [C1_LABEL, C2_LABEL][index] : String(index + 1);
  wrap.appendChild(caption);
  return wrap;
}

function sizeCrf(canvas, cssHeight = CRF_HEIGHT) {
  const cssWidth = Math.max(canvas.clientWidth || 640, 1);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = `${cssHeight}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssWidth, height: cssHeight };
}

function finitePoints(curve) {
  const points = [];
  for (let i = 0; i < curve.c1.length; i += 1) {
    if (curve.c1[i] == null || curve.mean[i] == null) continue;
    points.push({
      x: curve.c1[i],
      y: curve.mean[i],
      sem: curve.sem[i] || 0,
    });
  }
  return points;
}

function drawCrf(canvas, crf, axis, row) {
  const { ctx, width, height } = sizeCrf(canvas);
  const pad = { left: 42, right: 12, top: 52, bottom: 8 };
  const plotH = height - pad.top - pad.bottom;
  const natural = finitePoints(crf.natural);
  const matched = finitePoints(crf.matched);
  const ys = natural.concat(matched).map((point) => point.y + point.sem);
  const yMax = Math.max(...ys, 0.1);
  const canvasBox = canvas.getBoundingClientRect();
  const axisBox = axis.getBoundingClientRect();
  const centers = axisCenters(axis, row);
  const values = [...axis.querySelectorAll(".contrast-axis-mark")].map((mark) =>
    Number(mark.dataset.contrast)
  );
  const xOf = (value) =>
    axisBox.left - canvasBox.left + contrastX(values, centers, value);
  const yOf = (value) => pad.top + ((yMax - value) / yMax) * plotH;
  const dataXs = natural.concat(matched).map((point) => xOf(point.x));
  const yAxisX = Math.max(28, Math.min(...dataXs) - 18);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#1a1a1a";
  ctx.font = "13px Arial, Helvetica, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(`sparse coding unit ${crf.unitId} contrast responses`, width / 2, 16);

  ctx.strokeStyle = "#d0d0d0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(yAxisX, pad.top);
  ctx.lineTo(yAxisX, pad.top + plotH);
  ctx.stroke();

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of yTicks(0, yMax)) {
    const y = yOf(tick);
    ctx.strokeStyle = "#d0d0d0";
    ctx.beginPath();
    ctx.moveTo(yAxisX - 3, y);
    ctx.lineTo(yAxisX, y);
    ctx.stroke();
    ctx.fillText(String(tick), yAxisX - 5, y);
  }
  ctx.save();
  ctx.translate(11, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.fillText("amplitude", 0, 0);
  ctx.restore();

  function drawSeries(points, color) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xOf(point.x);
      const y = yOf(point.y);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    for (const point of points) {
      const x = xOf(point.x);
      const y = yOf(point.y);
      const yHi = yOf(point.y + point.sem);
      const yLo = yOf(Math.max(0, point.y - point.sem));
      ctx.beginPath();
      ctx.moveTo(x, yHi);
      ctx.lineTo(x, yLo);
      ctx.moveTo(x - 4.5, yHi);
      ctx.lineTo(x + 4.5, yHi);
      ctx.moveTo(x - 4.5, yLo);
      ctx.lineTo(x + 4.5, yLo);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  drawSeries(matched, "#1a8f1a");
  drawSeries(natural, "#1a1a1a");

  ctx.font = "11px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "alphabetic";
  const matchedLabel = "matched noise";
  const naturalLabel = "natural";
  const legendGap = 12;
  const matchedWidth = ctx.measureText(matchedLabel).width;
  const naturalWidth = ctx.measureText(naturalLabel).width;
  const legendRight = width - pad.right;
  const legendLeft = legendRight - matchedWidth - legendGap - naturalWidth;
  ctx.fillStyle = "#1a8f1a";
  ctx.fillText(matchedLabel, legendRight, 32);
  ctx.fillStyle = "#1a1a1a";
  ctx.fillText(naturalLabel, legendRight - matchedWidth - legendGap, 32);
  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("error bars: SEM", (legendLeft + legendRight) / 2, 46);
}

function drawSmallCrf(canvas, crf, showYLabel, yMax) {
  const { ctx, width, height } = sizeCrf(canvas, CRF_SMALL_HEIGHT);
  const pad = { left: showYLabel ? 36 : 22, right: 8, top: 10, bottom: 28 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const natural = finitePoints(crf.natural);
  const matched = finitePoints(crf.matched);
  const xs = natural.concat(matched).map((point) => point.x);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const xPad = 0.08 * (xMax - xMin || 1);
  const lo = xMin - xPad;
  const hi = xMax + xPad;
  const xOf = (value) => pad.left + ((value - lo) / (hi - lo)) * plotW;
  const yOf = (value) => pad.top + ((yMax - value) / yMax) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d0d0d0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + plotH);
  ctx.lineTo(pad.left + plotW, pad.top + plotH);
  ctx.stroke();

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of yTicks(0, yMax)) {
    const y = yOf(tick);
    ctx.strokeStyle = "#d0d0d0";
    ctx.beginPath();
    ctx.moveTo(pad.left - 3, y);
    ctx.lineTo(pad.left, y);
    ctx.stroke();
    if (showYLabel) ctx.fillText(String(tick), pad.left - 5, y);
  }
  if (showYLabel) {
    ctx.save();
    ctx.translate(10, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillStyle = "#666";
    ctx.fillText("amplitude", 0, 0);
    ctx.restore();
  }

  function drawSeries(points, color) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xOf(point.x);
      const y = yOf(point.y);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    for (const point of points) {
      const x = xOf(point.x);
      const y = yOf(point.y);
      const yHi = yOf(point.y + point.sem);
      const yLo = yOf(Math.max(0, point.y - point.sem));
      ctx.beginPath();
      ctx.moveTo(x, yHi);
      ctx.lineTo(x, yLo);
      ctx.moveTo(x - 2.5, yHi);
      ctx.lineTo(x + 2.5, yHi);
      ctx.moveTo(x - 2.5, yLo);
      ctx.lineTo(x + 2.5, yLo);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  drawSeries(matched, "#1a8f1a");
  drawSeries(natural, "#1a1a1a");

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  for (const tick of yTicks(lo, hi)) {
    ctx.fillText(String(tick), xOf(tick), height - 15);
  }
  if (showYLabel) ctx.fillText(C1_LABEL, pad.left + plotW / 2, height - 4);
}

function drawMiniCrf(canvas, crf, marks) {
  const { ctx, width, height } = sizeCrf(canvas, INFER_CRF_HEIGHT);
  const pad = { left: 32, right: 8, top: 8, bottom: 26 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const natural = finitePoints(crf.natural);
  const matched = finitePoints(crf.matched);
  const xs = natural.concat(matched).map((point) => point.x);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const xPad = 0.08 * (xMax - xMin || 1);
  const lo = xMin - xPad;
  const hi = xMax + xPad;
  const yMax = crfYMax([crf]);
  const xOf = (value) => pad.left + ((value - lo) / (hi - lo)) * plotW;
  const yOf = (value) => pad.top + ((yMax - value) / yMax) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d0d0d0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + plotH);
  ctx.lineTo(pad.left + plotW, pad.top + plotH);
  ctx.stroke();

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of yTicks(0, yMax)) {
    const y = yOf(tick);
    ctx.strokeStyle = "#d0d0d0";
    ctx.beginPath();
    ctx.moveTo(pad.left - 3, y);
    ctx.lineTo(pad.left, y);
    ctx.stroke();
    ctx.fillText(String(tick), pad.left - 5, y);
  }

  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1.2;
  for (const mark of marks) {
    const x = xOf(mark.x);
    ctx.strokeStyle = mark.color;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();
  }
  ctx.restore();

  function drawSeries(points, color) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xOf(point.x);
      const y = yOf(point.y);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    for (const point of points) {
      ctx.beginPath();
      ctx.arc(xOf(point.x), yOf(point.y), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  drawSeries(matched, "#1a8f1a");
  drawSeries(natural, "#1a1a1a");

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  for (const tick of yTicks(lo, hi)) {
    ctx.fillText(String(tick), xOf(tick), height - 14);
  }
  ctx.fillText(C1_LABEL, pad.left + plotW / 2, height - 4);
}

function crfYMax(units) {
  let yMax = 0.1;
  for (const unit of units) {
    for (const curve of [unit.natural, unit.matched]) {
      for (const point of finitePoints(curve)) {
        yMax = Math.max(yMax, point.y + point.sem);
      }
    }
  }
  return yMax;
}

function renderMatch(data, crf, stcUnits) {
  matchRoot.innerHTML = "";
  const eigLimit = mapLimit([data.stc1, data.stc2]);
  const basisLimit = mapLimit(data.bases);
  const imageLimit = mapLimit([data.natural, data.locked, data.partner]);
  const naturalLimit = mapLimit([data.natural]);

  const step1 = addMatchStep("a. for each unit, pick a natural image patch and compute inner product with significant eigenvectors (feature contrast)");
  step1.className = "match-eq-grid";
  const unitLabel = document.createElement("p");
  unitLabel.className = "unit-id match-unit";
  unitLabel.textContent = `unit ${data.unitId}`;
  const natural = makeMatchMap("natural", false);
  natural.wrap.classList.add("match-natural");
  const eig1 = makeMatchMap("significant\neigenvector 1", true);
  eig1.wrap.classList.add("match-eig1");
  const eig2 = makeMatchMap("significant\neigenvector 2", true);
  eig2.wrap.classList.add("match-eig2");
  const dot = document.createElement("div");
  dot.className = "match-op match-dot";
  dot.textContent = "·";
  const equals1 = document.createElement("div");
  equals1.className = "match-op match-eq1";
  equals1.textContent = "=";
  const equals2 = document.createElement("div");
  equals2.className = "match-op match-eq2";
  equals2.textContent = "=";
  const value1 = document.createElement("p");
  value1.className = "match-values match-c1";
  value1.appendChild(document.createTextNode(formatStat(data.c1)));
  const c1Label = document.createElement("span");
  c1Label.className = "match-c-label";
  c1Label.textContent = C1_LABEL;
  value1.appendChild(c1Label);
  const value2 = document.createElement("p");
  value2.className = "match-values match-c2";
  value2.appendChild(document.createTextNode(formatStat(data.c2)));
  const c2Label = document.createElement("span");
  c2Label.className = "match-c-label";
  c2Label.textContent = C2_LABEL;
  value2.appendChild(c2Label);
  step1.appendChild(unitLabel);
  step1.appendChild(natural.wrap);
  step1.appendChild(dot);
  step1.appendChild(eig1.wrap);
  step1.appendChild(equals1);
  step1.appendChild(value1);
  step1.appendChild(eig2.wrap);
  step1.appendChild(equals2);
  step1.appendChild(value2);
  drawPatch(natural.canvas, data.natural, naturalLimit);
  drawPatch(eig1.canvas, data.stc1, eigLimit);
  drawPatch(eig2.canvas, data.stc2, eigLimit);

  const shown = shownIndices(data.bases.length);
  const coeffPeak = Math.max(...data.coeffs.map((value) => Math.abs(value)), 1e-6);
  const step2 = addMatchStep("b. generate a basis consisting of the significant eigenvectors and orthogonal noise");
  step2.classList.add("match-seq");
  shown.forEach((index, slot) => {
    if (slot === 7) step2.appendChild(makeEllipsis());
    const label = index < 2 ? `significant\neigenvector ${index + 1}` : `noise basis ${index + 1}`;
    const map = makeMatchMap(label, index < 2);
    map.wrap.dataset.index = String(index);
    step2.appendChild(map.wrap);
    drawPatch(map.canvas, data.bases[index], basisLimit);
  });
  const basisBar = makeColorbar(basisLimit);
  basisBar.classList.add("match-colorbar");
  step2.appendChild(basisBar);

  const step3 = addMatchStep("c. fix feature weights, then draw remaining weights such that feature contrasts and patch norms are equivalent");
  step3.classList.add("match-seq");
  shown.forEach((index, slot) => {
    if (slot === 7) step3.appendChild(makeEllipsis());
    step3.appendChild(makeWeight(index, data.coeffs[index], coeffPeak));
  });

  const step4 = addMatchStep("d. construct stimulus");
  const step4Root = step4.parentElement;
  const step4Heading = step4Root.querySelector("h2");
  const step4Head = document.createElement("div");
  step4Head.className = "match-step-head";
  step4Root.insertBefore(step4Head, step4);
  step4Head.appendChild(step4Heading);
  const playButton = document.createElement("button");
  playButton.type = "button";
  playButton.className = "match-play";
  playButton.textContent = "play";
  step4Head.appendChild(playButton);
  const pauseButton = document.createElement("button");
  pauseButton.type = "button";
  pauseButton.className = "match-play";
  pauseButton.textContent = "pause";
  step4Head.appendChild(pauseButton);
  const countEl = document.createElement("span");
  countEl.className = "match-count";
  step4Head.appendChild(countEl);
  placeStepCopy(step4Root);
  const naturalPair = makeMatchMap("natural", false, "natural");
  const built = makeMatchMap("matched noise", false, "noise");
  const naturalNorm = document.createElement("div");
  naturalNorm.className = "map-norm map-label-natural";
  naturalPair.wrap.appendChild(naturalNorm);
  const noiseNorm = document.createElement("div");
  noiseNorm.className = "map-norm map-label-noise";
  built.wrap.appendChild(noiseNorm);
  naturalPair.wrap.classList.add("match-pair-map");
  built.wrap.classList.add("match-pair-map");
  step4.appendChild(naturalPair.wrap);
  step4.appendChild(built.wrap);
  const imageBar = makeColorbar(imageLimit);
  imageBar.classList.add("match-colorbar");
  step4.appendChild(imageBar);
  drawPatch(naturalPair.canvas, data.natural, imageLimit);
  drawPatch(built.canvas, data.partner, imageLimit);
  setPairCaption(naturalNorm, data.natural, data.stc1, data.stc2);
  setPairCaption(noiseNorm, data.partner, data.stc1, data.stc2);

  const galleryMaps = data.gallery.flatMap((pair) => [pair.natural, pair.partner]);
  const galleryLimit = mapLimit(galleryMaps);
  const step5 = addMatchStep("e. repeat for natural images of varying contrasts");
  const step5Root = step5.parentElement;
  const step5Heading = step5Root.querySelector("h2");
  const pairHead = document.createElement("div");
  pairHead.className = "match-56-head";
  step5Root.insertBefore(pairHead, step5);
  const colE = document.createElement("div");
  colE.className = "match-56-col";
  colE.appendChild(step5Heading);
  pairHead.appendChild(colE);
  step5.classList.add("match-gallery");
  const crfSlot = document.createElement("div");
  crfSlot.className = "match-crf-slot";
  const axis = makeContrastAxis(data.gallery.map((pair) => pair.contrast));
  const naturalRow = document.createElement("div");
  naturalRow.className = "match-gallery-row match-gallery-natural";
  const noiseRow = document.createElement("div");
  noiseRow.className = "match-gallery-row match-gallery-noise";
  data.gallery.forEach((pair, index) => {
    const naturalMap = makeMatchMap(index === 0 ? "natural" : "", false, "natural");
    const noiseMap = makeMatchMap(index === 0 ? "matched noise" : "", false, "noise");
    naturalRow.appendChild(naturalMap.wrap);
    noiseRow.appendChild(noiseMap.wrap);
    drawPatch(naturalMap.canvas, pair.natural, galleryLimit);
    drawPatch(noiseMap.canvas, pair.partner, galleryLimit);
  });
  const galleryBar = makeColorbar(galleryLimit);
  galleryBar.classList.add("match-colorbar");
  step5.appendChild(crfSlot);
  step5.appendChild(axis);
  step5.appendChild(naturalRow);
  step5.appendChild(noiseRow);
  step5.appendChild(galleryBar);

  const step6 = addMatchStep("f. run sparse coding inference; plot contrast response");
  const step6Root = step6.parentElement;
  const step6Heading = step6Root.querySelector("h2");
  const step6Head = document.createElement("div");
  step6Head.className = "match-step-head";
  step6Head.id = "section-2f";
  step6Root.insertBefore(step6Head, step6);
  step6Head.appendChild(step6Heading);
  const showButton = document.createElement("button");
  showButton.type = "button";
  showButton.className = "match-play";
  showButton.textContent = "show";
  step6Head.appendChild(showButton);
  step6Root.removeChild(step6);
  const colF = document.createElement("div");
  colF.className = "match-56-col";
  colF.appendChild(step6Head);
  pairHead.appendChild(colF);
  const copy5 = document.getElementById("copy-2e");
  const copy6 = document.getElementById("copy-2f");
  if (copy5) colE.appendChild(copy5);
  if (copy6) colF.appendChild(copy6);
  matchRoot.removeChild(step6Root);

  const crfCanvas = makeCanvas(640, CRF_HEIGHT, "match-crf");
  crfCanvas.hidden = true;
  crfSlot.appendChild(crfCanvas);

  const unit107 = crf.units.find((unit) => unit.unitId === data.unitId) || crf.units[0];
  const step7 = addMatchStep("g. do for all units with exactly 2 significant eigenvectors.");
  step7.classList.add("match-all-crf");
  const eigRow = document.createElement("div");
  eigRow.className = "match-all-eigs";
  const plotRow = document.createElement("div");
  plotRow.className = "match-all-plots";
  const yMax = crfYMax(crf.units);
  const allViews = crf.units.map((unitCrf, index) => {
    const stcUnit = stcUnits.find((unit) => unit.id === unitCrf.unitId);
    const cell = document.createElement("article");
    cell.className = "match-all-unit";
    const title = document.createElement("p");
    title.className = "unit-id";
    title.textContent = `unit ${unitCrf.unitId}`;
    cell.appendChild(title);
    const eigWrap = document.createElement("div");
    eigWrap.className = "map stc-map match-all-eig";
    const eigCanvas = makeCanvas(PATCH, PATCH);
    eigWrap.appendChild(eigCanvas);
    const eigLabel = document.createElement("div");
    eigLabel.className = "map-label";
    eigLabel.innerHTML = "significant<br>eigenvectors";
    eigWrap.appendChild(eigLabel);
    cell.appendChild(eigWrap);
    eigRow.appendChild(cell);
    const plot = makeCanvas(220, CRF_SMALL_HEIGHT, "match-crf-small");
    plotRow.appendChild(plot);
    const limit = unitLimit(stcUnit);
    return { unit: stcUnit, canvas: eigCanvas, limit, plot, crf: unitCrf, showYLabel: index === 0 };
  });
  const legend = document.createElement("div");
  legend.className = "match-all-legend";
  legend.innerHTML =
    '<span class="map-label-natural">natural</span> ' +
    '<span class="map-label-noise">matched noise</span> ' +
    '<span class="match-all-sem">error bars: SEM</span>';
  step7.appendChild(eigRow);
  step7.appendChild(legend);
  step7.appendChild(plotRow);
  allViews.forEach((view) => {
    drawSmallCrf(view.plot, view.crf, view.showYLabel, yMax);
  });

  return {
    data,
    crf: unit107,
    builtCanvas: built.canvas,
    noiseNorm,
    imageLimit,
    playId: 0,
    playing: false,
    build: null,
    playButton,
    pauseButton,
    countEl,
    showButton,
    crfCanvas,
    crfSlot,
    axis,
    galleryRow: naturalRow,
    allViews,
    yMax,
  };
}

function matchDelay(index, last) {
  if (index < 7) return MATCH_OPENING_MS;
  return index === last ? MATCH_VISIBLE_MS : MATCH_HIDDEN_MS;
}

function clearMatchHighlight() {
  for (const node of document.querySelectorAll(".match-map.active, .match-weight.active, .match-ellipsis.active")) {
    node.classList.remove("active");
  }
}

function highlightMatchStep(index, last) {
  clearMatchHighlight();
  if (index >= 7 && index < last) {
    for (const node of document.querySelectorAll(".match-ellipsis")) {
      node.classList.add("active");
    }
    return;
  }
  const basis = document.querySelector(`#match .match-map[data-index="${index}"]`);
  const weight = document.querySelector(`#match .match-weight[data-index="${index}"]`);
  if (basis) basis.classList.add("active");
  if (weight) weight.classList.add("active");
}

function addBasisTerm(accum, basis, weight) {
  for (let i = 0; i < accum.length; i += 1) {
    accum[i] += PATCH * weight * basis[i];
  }
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function pauseMatch(view) {
  view.playId += 1;
  view.playing = false;
}

async function playMatch(view) {
  if (view.playing) return;
  const playId = view.playId + 1;
  view.playId = playId;
  view.playing = true;
  const last = view.data.bases.length - 1;
  if (!view.build) {
    const accum = new Array(view.data.partner.length).fill(0);
    view.build = { accum, next: 0 };
    clearMatchHighlight();
    view.countEl.textContent = `0 / ${last + 1}`;
    drawPatch(view.builtCanvas, accum, view.imageLimit);
    setPairCaption(view.noiseNorm, accum, view.data.stc1, view.data.stc2);
    await wait(MATCH_OPENING_MS);
    if (view.playId !== playId) return;
  }
  const { accum } = view.build;
  for (let index = view.build.next; index <= last; index += 1) {
    if (view.playId !== playId) return;
    highlightMatchStep(index, last);
    addBasisTerm(accum, view.data.bases[index], view.data.coeffs[index]);
    drawPatch(view.builtCanvas, accum, view.imageLimit);
    setPairCaption(view.noiseNorm, accum, view.data.stc1, view.data.stc2);
    view.countEl.textContent = `${index + 1} / ${last + 1}`;
    view.build.next = index + 1;
    await wait(matchDelay(index, last));
  }
  if (view.playId !== playId) return;
  view.build = null;
  view.playing = false;
  highlightMatchStep(last, last);
  drawPatch(view.builtCanvas, view.data.partner, view.imageLimit);
  setPairCaption(view.noiseNorm, view.data.partner, view.data.stc1, view.data.stc2);
  view.countEl.textContent = `${last + 1} / ${last + 1}`;
}

function sizeTrace(canvas) {
  const cssWidth = Math.max(canvas.clientWidth || 280, 1);
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(cssWidth * dpr);
  const pixelHeight = Math.round(INFER_TRACE_HEIGHT * dpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
    canvas.style.height = `${INFER_TRACE_HEIGHT}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssWidth, height: INFER_TRACE_HEIGHT };
}

function inferFrameCount(data) {
  return data.naturalTrace.amp.length - 1;
}

function inferStepAt(data, frame) {
  return frame * (data.stepStride || 1);
}

function drawTrace(canvas, natural, matched, step, lastStep) {
  const { ctx, width, height } = sizeTrace(canvas);
  const pad = { left: 36, right: 8, top: 10, bottom: 22 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const values = natural.concat(matched);
  const yMin = Math.min(0, ...values);
  const yMax = Math.max(...values, 0.1);
  const yPad = 0.08 * (yMax - yMin || 1);
  const lo = yMin - (yMin < 0 ? yPad : 0);
  const hi = yMax + yPad;
  const last = natural.length - 1;
  const xOf = (index) => pad.left + (index / last) * plotW;
  const yOf = (value) => pad.top + ((hi - value) / (hi - lo)) * plotH;
  const playhead = Math.max(0, Math.min(last, step));

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d0d0d0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + plotH);
  ctx.lineTo(pad.left + plotW, pad.top + plotH);
  ctx.stroke();

  ctx.fillStyle = "#666";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of yTicks(lo, hi)) {
    const y = yOf(tick);
    ctx.beginPath();
    ctx.moveTo(pad.left - 3, y);
    ctx.lineTo(pad.left, y);
    ctx.stroke();
    ctx.fillText(String(tick), pad.left - 5, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("0", xOf(0), height - 6);
  ctx.fillText(String(lastStep == null ? last : lastStep), xOf(last), height - 6);
  ctx.fillText("step", pad.left + plotW / 2, height - 6);

  function drawSeries(series, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let index = 0; index <= last; index += 1) {
      const x = xOf(index);
      const y = yOf(series[index]);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  drawSeries(matched, "#1a8f1a");
  drawSeries(natural, "#1a1a1a");
  ctx.strokeStyle = "#1a1a1a";
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(xOf(playhead), pad.top);
  ctx.lineTo(xOf(playhead), pad.top + plotH);
  ctx.stroke();
  ctx.setLineDash([]);
}

function rankedByDrive(drives, unitId, count) {
  const rest = drives
    .map((value, index) => ({ id: index, value }))
    .filter((item) => item.id !== unitId)
    .sort((a, b) => b.value - a.value)
    .slice(0, count - 1)
    .map((item) => item.id);
  return [unitId].concat(rest);
}

function coeffPeak(data, naturalIds, matchedIds) {
  let peak = 0.1;
  const sides = [
    [data.naturalDrive, data.naturalTrace.amps, naturalIds],
    [data.matchedDrive, data.matchedTrace.amps, matchedIds],
  ];
  for (const [drives, amps, ids] of sides) {
    for (const frame of amps) {
      for (const id of ids) {
        peak = Math.max(peak, drives[id], frame[id]);
      }
    }
  }
  return peak;
}

function featurePixels(dictFirst, dictSecond, amp, phi) {
  if (!dictFirst || !dictSecond) {
    throw new Error("missing dictionary feature for a displayed unit");
  }
  const first = amp * Math.cos(phi);
  const second = amp * Math.sin(phi);
  const pixels = new Array(dictFirst.length);
  if (amp > 1e-3) {
    for (let i = 0; i < pixels.length; i += 1) {
      pixels[i] = first * dictFirst[i] + second * dictSecond[i];
    }
  } else {
    for (let i = 0; i < pixels.length; i += 1) pixels[i] = dictFirst[i];
  }
  return pixels;
}

function formatTick(value) {
  return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(2)));
}

function formatBarTick(value) {
  if (Number.isInteger(value) || Math.abs(value - Math.round(value)) < 1e-6) {
    return String(Math.round(value));
  }
  if (Math.abs(value) >= 1) return String(Number(value.toFixed(1)));
  return String(Number(value.toFixed(2)));
}

function drawBarAxis(root, peak) {
  let axis = root.querySelector(":scope > .infer-bar-axis");
  if (!axis) {
    axis = document.createElement("div");
    axis.className = "infer-bar-axis";
    root.insertBefore(axis, root.firstChild);
  }
  axis.innerHTML = "";
  const ticks = [0, peak / 2, peak];
  for (const tick of ticks) {
    const label = document.createElement("span");
    label.className = "infer-bar-tick";
    label.textContent = formatBarTick(tick);
    label.style.bottom = `${(100 * tick) / peak}%`;
    if (tick === 0) label.dataset.edge = "low";
    if (tick === peak) label.dataset.edge = "high";
    axis.appendChild(label);
  }
}

function ensureBars(root, ids, noise) {
  const sameIds = root._barIds && root._barIds.length === ids.length
    && root._barIds.every((id, index) => id === ids[index]);
  if (sameIds && root._barNoise === noise && root._bars) return root._bars;
  root.innerHTML = "";
  const bars = ids.map((id) => {
    const item = document.createElement("div");
    item.className = "infer-coeff";
    const feature = makeCanvas(PATCH, PATCH, "infer-coeff-map");
    const featureWrap = document.createElement("div");
    featureWrap.appendChild(feature);
    const stack = document.createElement("div");
    stack.className = "infer-coeff-stack";
    const drive = document.createElement("div");
    drive.className = "infer-coeff-drive";
    const amp = document.createElement("div");
    amp.className = noise ? "infer-coeff-amp infer-coeff-amp-noise" : "infer-coeff-amp";
    stack.appendChild(drive);
    stack.appendChild(amp);
    const label = document.createElement("div");
    label.className = "infer-coeff-id";
    item.appendChild(featureWrap);
    item.appendChild(stack);
    item.appendChild(label);
    root.appendChild(item);
    return { feature, featureWrap, drive, amp, label };
  });
  root._bars = bars;
  root._barIds = ids.slice();
  root._barNoise = noise;
  return bars;
}

function renderBars(root, amps, drives, phis, ids, peak, noise, dictFirst, dictSecond, unitId) {
  const bars = ensureBars(root, ids, noise);
  drawBarAxis(root, peak);
  ids.forEach((id, index) => {
    const bar = bars[index];
    const pixels = featurePixels(dictFirst[id], dictSecond[id], amps[id], phis[id]);
    drawPatch(bar.feature, pixels, mapLimit([pixels]));
    bar.feature.style.opacity = amps[id] > 1e-3 ? "1" : "0.38";
    bar.featureWrap.className = id === unitId ? "infer-coeff-map-wrap infer-coeff-target" : "infer-coeff-map-wrap";
    bar.drive.style.height = `${(100 * Math.max(drives[id], 0)) / peak}%`;
    bar.amp.style.height = `${(100 * Math.max(amps[id], 0)) / peak}%`;
    bar.label.textContent = String(id);
  });
}

function inferPlayheadStep(data, playhead) {
  return Math.min(data.nSteps, Math.round(playhead * (data.stepStride || 1)));
}

function drawInferPlayhead(view, playhead) {
  view.playhead = playhead;
  view.countEl.textContent = `${inferPlayheadStep(view.data, playhead)} / ${view.data.nSteps} inference steps`;
  drawTrace(view.ampPlot, view.data.naturalTrace.amp, view.data.matchedTrace.amp, playhead, view.data.nSteps);
  drawTrace(view.inhibPlot, view.data.naturalTrace.inhib, view.data.matchedTrace.inhib, playhead, view.data.nSteps);
}

function showInferStep(view, frame, playhead) {
  view.step = frame;
  view.playhead = playhead == null ? frame : playhead;
  view.countEl.textContent = `${inferPlayheadStep(view.data, view.playhead)} / ${view.data.nSteps} inference steps`;
  drawPatch(view.naturalRecon, view.data.naturalTrace.recon[frame], view.patchLimit);
  drawPatch(view.matchedRecon, view.data.matchedTrace.recon[frame], view.patchLimit);
  drawInferPlayhead(view, view.playhead);
  renderBars(
    view.naturalBars,
    view.data.naturalTrace.amps[frame],
    view.data.naturalDrive,
    view.data.naturalTrace.phis[frame],
    view.naturalIds,
    view.peak,
    false,
    view.data.dictFirst,
    view.data.dictSecond,
    view.data.unitId
  );
  renderBars(
    view.matchedBars,
    view.data.matchedTrace.amps[frame],
    view.data.matchedDrive,
    view.data.matchedTrace.phis[frame],
    view.matchedIds,
    view.peak,
    true,
    view.data.dictFirst,
    view.data.dictSecond,
    view.data.unitId
  );
}

function inferExampleData(payload, example) {
  return {
    ...example,
    unitId: payload.unitId,
    nSteps: payload.nSteps,
    nFrames: payload.nFrames || payload.nSteps,
    stepStride: payload.stepStride || 1,
    dictFirst: payload.dictFirst,
    dictSecond: payload.dictSecond,
  };
}

function inferUnitUrl(unitId) {
  return `./assets/slca_jfb_lam0.4/infer_${unitId}.json?v=${ASSET_VERSION}`;
}

function ensureInferUnit(view, unitId) {
  if (view.payloads[unitId]) {
    return Promise.resolve(view.payloads[unitId]);
  }
  if (!view.inferLoads) view.inferLoads = {};
  if (!view.inferLoads[unitId]) {
    view.inferLoads[unitId] = loadJson(inferUnitUrl(unitId)).then((payload) => {
      view.payloads[unitId] = payload;
      return payload;
    }).finally(() => {
      delete view.inferLoads[unitId];
    });
  }
  return view.inferLoads[unitId];
}

function prefetchInferUnits(view, unitIds) {
  unitIds.forEach((unitId) => {
    ensureInferUnit(view, unitId).catch(() => {});
  });
}

function drawInferEigs(view, unit) {
  const eigLimit = mapLimit(unit.stc);
  view.eigCanvases.forEach((canvas, index) => {
    drawPatch(canvas, unit.stc[index], eigLimit);
  });
}

function applyInferExample(view, exampleIndex) {
  pauseInfer(view);
  const example = view.payload.examples[exampleIndex];
  const data = inferExampleData(view.payload, example);
  view.exampleIndex = exampleIndex;
  view.data = data;
  view.patchLimit = mapLimit([data.natural, data.matched]);
  view.naturalIds = rankedByDrive(data.naturalDrive, data.unitId, INFER_BAR_COUNT);
  view.matchedIds = rankedByDrive(data.matchedDrive, data.unitId, INFER_BAR_COUNT);
  view.peak = coeffPeak(data, view.naturalIds, view.matchedIds);
  view.contrastMarks = [{ x: data.c1, color: "#1a1a1a" }];
  view.exampleButtons.forEach((button, index) => {
    button.classList.toggle("active", index === exampleIndex);
  });
  const labels = view.colorbar.querySelectorAll(".colorbar-label");
  labels[0].textContent = formatLimit(view.patchLimit);
  labels[1].textContent = `-${formatLimit(view.patchLimit)}`;
  drawPatch(view.naturalImage, data.natural, view.patchLimit);
  drawPatch(view.matchedImage, data.matched, view.patchLimit);
  showInferStep(view, 0);
  drawMiniCrf(view.miniCrf, view.crf, view.contrastMarks);
  syncInferColorbar();
  syncInferBars();
}

async function applyInferUnit(view, unitId) {
  pauseInfer(view);
  view.unitSelect.disabled = true;
  try {
    await ensureInferUnit(view, unitId);
  } finally {
    view.unitSelect.disabled = false;
  }
  const payload = view.payloads[unitId];
  const unit = view.stcUnits.find((item) => item.id === unitId);
  const crf = view.crfUnits.find((item) => item.unitId === unitId);
  view.payload = payload;
  view.crf = crf;
  view.unitSelect.value = String(unitId);
  view.ampLabel.textContent = `amplitude of unit ${unitId}`;
  view.inhibLabel.textContent = `inhibition onto unit ${unitId}`;
  drawInferEigs(view, unit);
  applyInferExample(view, 0);
}

function renderInfer(payload, unit, crf, unitIds, stcUnits, crfUnits) {
  inferRoot.innerHTML = "";
  const data = inferExampleData(payload, payload.examples[0]);
  const head = document.createElement("div");
  head.className = "infer-head";
  const unitSelect = document.createElement("select");
  unitSelect.className = "infer-unit";
  unitSelect.setAttribute("aria-label", "unit");
  for (const unitId of unitIds) {
    const option = document.createElement("option");
    option.value = String(unitId);
    option.textContent = `unit ${unitId}`;
    if (unitId === data.unitId) option.selected = true;
    unitSelect.appendChild(option);
  }
  const examples = document.createElement("div");
  examples.className = "infer-examples";
  const exampleButtons = payload.examples.map((example, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "match-play infer-example";
    button.textContent = example.label;
    if (index === 0) button.classList.add("active");
    examples.appendChild(button);
    return button;
  });
  const controls = document.createElement("div");
  controls.className = "infer-controls";
  const playButton = document.createElement("button");
  playButton.type = "button";
  playButton.className = "match-play";
  playButton.textContent = "play";
  const pauseButton = document.createElement("button");
  pauseButton.type = "button";
  pauseButton.className = "match-play";
  pauseButton.textContent = "pause";
  const countEl = document.createElement("span");
  countEl.className = "match-count";
  controls.appendChild(playButton);
  controls.appendChild(pauseButton);
  controls.appendChild(countEl);
  head.appendChild(unitSelect);
  head.appendChild(examples);
  head.appendChild(controls);
  inferRoot.appendChild(head);

  const maps = document.createElement("div");
  maps.className = "infer-maps";
  const naturalImage = makeMatchMap("natural", false, "natural");
  const matchedImage = makeMatchMap("matched noise", false, "noise");
  const naturalRecon = makeMatchMap("");
  const matchedRecon = makeMatchMap("");
  naturalImage.wrap.classList.add("infer-natural");
  matchedImage.wrap.classList.add("infer-matched");
  naturalRecon.wrap.classList.add("infer-natural-recon");
  matchedRecon.wrap.classList.add("infer-matched-recon");
  const imageLabel = document.createElement("div");
  imageLabel.className = "infer-col-label infer-image-label";
  imageLabel.textContent = "image";
  const reconLabel = document.createElement("div");
  reconLabel.className = "infer-col-label infer-recon-label";
  reconLabel.textContent = "reconstruction";
  const patchLimit = mapLimit([data.natural, data.matched]);
  const colorbar = makeColorbar(patchLimit);
  colorbar.classList.add("infer-colorbar");
  for (const node of [
    imageLabel,
    reconLabel,
    naturalImage.wrap,
    naturalRecon.wrap,
    matchedImage.wrap,
    matchedRecon.wrap,
    colorbar,
  ]) {
    maps.appendChild(node);
  }
  const top = document.createElement("div");
  top.className = "infer-top";
  top.appendChild(maps);

  const side = document.createElement("div");
  side.className = "infer-side";
  const sideTop = document.createElement("div");
  sideTop.className = "infer-side-top";
  const eigs = document.createElement("div");
  eigs.className = "infer-eigs";
  const eigCanvases = [];
  for (const feature of unit.stc) {
    const wrap = document.createElement("div");
    wrap.className = "map stc-map infer-eig";
    const canvas = makeCanvas(PATCH, PATCH);
    wrap.appendChild(canvas);
    eigs.appendChild(wrap);
    eigCanvases.push(canvas);
  }
  const eigLimit = mapLimit(unit.stc);
  eigCanvases.forEach((canvas, index) => {
    drawPatch(canvas, unit.stc[index], eigLimit);
  });
  const miniCrf = makeCanvas(260, INFER_CRF_HEIGHT, "infer-mini-crf");
  sideTop.appendChild(eigs);
  sideTop.appendChild(miniCrf);
  side.appendChild(sideTop);

  const bars = document.createElement("div");
  bars.className = "infer-bars";
  const naturalBars = document.createElement("div");
  naturalBars.className = "infer-coeff-row";
  const matchedBars = document.createElement("div");
  matchedBars.className = "infer-coeff-row";
  const naturalBarsLabel = document.createElement("p");
  naturalBarsLabel.className = "map-label map-label-natural";
  naturalBarsLabel.textContent = "natural";
  const matchedBarsLabel = document.createElement("p");
  matchedBarsLabel.className = "map-label map-label-noise";
  matchedBarsLabel.textContent = "matched noise";
  const barKey = document.createElement("p");
  barKey.className = "infer-bar-key";
  barKey.textContent = "pale bar is drive; solid bar is amplitude";
  bars.appendChild(barKey);
  bars.appendChild(naturalBarsLabel);
  bars.appendChild(naturalBars);
  bars.appendChild(matchedBarsLabel);
  bars.appendChild(matchedBars);
  side.appendChild(bars);
  top.appendChild(side);
  inferRoot.appendChild(top);

  const traces = document.createElement("div");
  traces.className = "infer-traces";
  const ampPlot = makeCanvas(280, INFER_TRACE_HEIGHT, "infer-trace");
  const inhibPlot = makeCanvas(280, INFER_TRACE_HEIGHT, "infer-trace");
  const ampLabel = document.createElement("p");
  const inhibLabel = document.createElement("p");
  for (const [caption, label, canvas] of [
    [ampLabel, `amplitude of unit ${data.unitId}`, ampPlot],
    [inhibLabel, `inhibition onto unit ${data.unitId}`, inhibPlot],
  ]) {
    const cell = document.createElement("div");
    caption.className = "infer-trace-label";
    caption.textContent = label;
    cell.appendChild(caption);
    cell.appendChild(canvas);
    traces.appendChild(cell);
  }
  inferRoot.appendChild(traces);

  drawPatch(naturalImage.canvas, data.natural, patchLimit);
  drawPatch(matchedImage.canvas, data.matched, patchLimit);

  const naturalIds = rankedByDrive(data.naturalDrive, data.unitId, INFER_BAR_COUNT);
  const matchedIds = rankedByDrive(data.matchedDrive, data.unitId, INFER_BAR_COUNT);
  const view = {
    payload,
    payloads: { [payload.unitId]: payload },
    stcUnits,
    crfUnits,
    data,
    exampleIndex: 0,
    unitSelect,
    exampleButtons,
    eigCanvases,
    ampLabel,
    inhibLabel,
    step: 0,
    playhead: 0,
    playId: 0,
    playButton,
    pauseButton,
    countEl,
    naturalImage: naturalImage.canvas,
    matchedImage: matchedImage.canvas,
    naturalRecon: naturalRecon.canvas,
    matchedRecon: matchedRecon.canvas,
    ampPlot,
    inhibPlot,
    naturalBars,
    matchedBars,
    naturalIds,
    matchedIds,
    peak: coeffPeak(data, naturalIds, matchedIds),
    patchLimit,
    colorbar,
    miniCrf,
    crf,
    contrastMarks: [{ x: data.c1, color: "#1a1a1a" }],
  };
  exampleButtons.forEach((button, index) => {
    button.addEventListener("click", () => {
      applyInferExample(view, index);
    });
  });
  unitSelect.addEventListener("change", () => {
    applyInferUnit(view, Number(unitSelect.value)).catch((error) => {
      unitSelect.value = String(view.payload.unitId);
      const message = document.createElement("p");
      message.textContent = String(error);
      document.body.appendChild(message);
    });
  });
  showInferStep(view, 0);
  drawMiniCrf(view.miniCrf, view.crf, view.contrastMarks);
  syncInferColorbar();
  syncInferBars();
  return view;
}

function syncInferBars() {
  const lastImg = document.querySelector("#infer .infer-matched canvas");
  const lastStack = document.querySelector(
    "#infer .infer-bars .infer-coeff-row:last-of-type .infer-coeff-stack"
  );
  const bars = document.querySelector("#infer .infer-bars");
  const sideTop = document.querySelector("#infer .infer-side-top");
  if (!lastImg || !lastStack || !bars || !sideTop) return;
  bars.style.marginTop = "0px";
  const imgBottom = lastImg.getBoundingClientRect().bottom;
  const stackBottom = lastStack.getBoundingClientRect().bottom;
  let shift = stackBottom - imgBottom;
  if (shift > 0) {
    const minTop = sideTop.getBoundingClientRect().bottom + 4;
    const barsTop = bars.getBoundingClientRect().top;
    if (barsTop - shift < minTop) shift = Math.max(0, barsTop - minTop);
  }
  bars.style.marginTop = `${-shift}px`;
}

function syncInferColorbar() {
  const first = document.querySelector("#infer .infer-natural canvas");
  const last = document.querySelector("#infer .infer-matched canvas");
  const wrap = document.querySelector("#infer .infer-colorbar");
  const bar = wrap && wrap.querySelector(".colorbar-bar");
  if (!first || !last || !wrap || !bar) return;
  wrap.style.marginTop = "0px";
  wrap.style.height = "auto";
  const imageTop = first.getBoundingClientRect().top;
  const imageBottom = last.getBoundingClientRect().bottom;
  const wrapTop = wrap.getBoundingClientRect().top;
  wrap.style.marginTop = `${imageTop - wrapTop}px`;
  wrap.style.height = `${imageBottom - imageTop}px`;
  bar.style.height = "100%";
}

function pauseInfer(view) {
  view.playId += 1;
  stcSpinPaused = false;
  const playhead = view.playhead == null ? view.step : view.playhead;
  const frame = Math.max(0, Math.min(inferFrameCount(view.data), Math.round(playhead)));
  showInferStep(view, frame);
}

function playInfer(view) {
  const playId = view.playId + 1;
  view.playId = playId;
  const lastFrame = inferFrameCount(view.data);
  let startPlayhead = view.playhead == null ? view.step : view.playhead;
  if (startPlayhead >= lastFrame) startPlayhead = 0;
  const startFrame = Math.max(0, Math.min(lastFrame, Math.floor(startPlayhead)));
  showInferStep(view, startFrame, startPlayhead);
  stcSpinPaused = true;
  const startTime = performance.now();

  function tick(now) {
    if (view.playId !== playId) return;
    const playhead = Math.min(lastFrame, startPlayhead + (now - startTime) / INFER_STEP_MS);
    const frame = Math.max(0, Math.min(lastFrame, Math.floor(playhead)));
    if (frame !== view.step) showInferStep(view, frame, playhead);
    else drawInferPlayhead(view, playhead);
    if (playhead < lastFrame) {
      requestAnimationFrame(tick);
      return;
    }
    showInferStep(view, lastFrame);
    stcSpinPaused = false;
  }

  requestAnimationFrame(tick);
}

async function loadJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`failed to load ${url}`);
  }
  return response.json();
}

async function main() {
  const [data, match, crf] = await Promise.all([
    loadJson(DATA_URL),
    loadJson(MATCH_URL),
    loadJson(CRF_URL),
  ]);
  const views = renderUnits(data);
  const matchView = renderMatch(match, crf, data.units);
  matchView.playButton.addEventListener("click", () => {
    playMatch(matchView);
  });
  matchView.pauseButton.addEventListener("click", () => {
    pauseMatch(matchView);
  });
  matchView.showButton.addEventListener("click", () => {
    matchView.crfCanvas.hidden = false;
    placeContrastAxis(matchView.axis, matchView.galleryRow, matchView.crf);
    drawCrf(matchView.crfCanvas, matchView.crf, matchView.axis, matchView.galleryRow);
  });
  fitGalleryForCrf(matchView.axis, matchView.galleryRow, matchView.crf);
  syncColorbars();
  placeContrastAxis(matchView.axis, matchView.galleryRow, matchView.crf);
  let inferView = null;
  window.addEventListener("resize", () => {
    views.forEach((view, index) => drawSpectrum(view.spectrum, view.unit, index === 0));
    fitGalleryForCrf(matchView.axis, matchView.galleryRow, matchView.crf);
    syncColorbars();
    const shown = !matchView.crfCanvas.hidden;
    placeContrastAxis(matchView.axis, matchView.galleryRow, matchView.crf);
    if (shown) {
      drawCrf(matchView.crfCanvas, matchView.crf, matchView.axis, matchView.galleryRow);
    }
    matchView.allViews.forEach((view) => {
      drawSmallCrf(view.plot, view.crf, view.showYLabel, matchView.yMax);
    });
    if (inferView) {
      showInferStep(inferView, inferView.step);
      drawMiniCrf(inferView.miniCrf, inferView.crf, inferView.contrastMarks);
      syncInferColorbar();
      syncInferBars();
    }
  });
  const start = performance.now();
  function tick(now) {
    if (stcSpinPaused) {
      if (stcSpinPausedAt == null) stcSpinPausedAt = now;
    } else {
      if (stcSpinPausedAt != null) {
        stcSpinPausedTotal += now - stcSpinPausedAt;
        stcSpinPausedAt = null;
      }
      const elapsed = Math.max(0, now - start - stcSpinPausedTotal);
      const phase = (elapsed / 1000) * SPIN_HZ * Math.PI * 2;
      drawFrame(views, phase);
      for (const view of matchView.allViews) {
        const stc = spinMap(view.unit.stc[0], view.unit.stc[1], phase);
        drawPatch(view.canvas, stc, view.limit);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  const inferIndex = await loadJson(INFER_URL);
  const infer = await loadJson(inferUnitUrl(inferIndex.defaultUnit));
  const inferUnit = data.units.find((unit) => unit.id === infer.unitId);
  const inferCrf = crf.units.find((unit) => unit.unitId === infer.unitId);
  inferView = renderInfer(
    infer,
    inferUnit,
    inferCrf,
    inferIndex.unitIds,
    data.units,
    crf.units
  );
  inferView.playButton.addEventListener("click", () => {
    playInfer(inferView);
  });
  inferView.pauseButton.addEventListener("click", () => {
    pauseInfer(inferView);
  });
  prefetchInferUnits(inferView, inferIndex.unitIds);
  scrollToHash();
  window.addEventListener("hashchange", scrollToHash);
}

function scrollToHash() {
  const id = decodeURIComponent(location.hash.slice(1));
  if (!id) return;
  const target = document.getElementById(id);
  if (target) target.scrollIntoView({ block: "start" });
}

main().catch((error) => {
  const message = document.createElement("p");
  message.textContent = String(error);
  document.body.appendChild(message);
});
