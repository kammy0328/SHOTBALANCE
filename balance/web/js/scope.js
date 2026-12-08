// 미니 스코프 (웨이브폼 · RGB 퍼레이드 · 벡터스코프) 와 클리핑 표시.
// 입력은 썸네일 캔버스에 그려진 8비트 RGB 그대로다: "Resolve 화면" 이면 Resolve 의 출력(감마 2.4 기준 코드값),
// "ShotBalance" 면 앱의 미리보기 톤이다. 그래서 % 눈금은 Resolve 화면에서만 출력 신호와 같다.

const WY = [0.2126, 0.7152, 0.0722];          // Rec.709 휘도
const SKIN_DEG = 123;                          // 스킨톤 라인 (벡터스코프, +Cb 에서 반시계)
const LOW_SPAN = 2;                            // 바닥 + 이 코드값까지를 '바닥에 붙음' 으로 본다
const LOW_MAX = 30;                            // 바닥이 이보다 밝으면 (약 12%) 뭉개진 블랙이 아니다
const HIGH = 253;                              // 한 채널이라도 이 이상이면 클립

/** 블랙 바닥에 붙은 픽셀(1) · 하이라이트 클립(2). 레터박스 · 필러박스 띠는 빼고 비율을 잰다. */
export function clipInfo(d, w, h) {
  const n = w * h, y = new Uint8Array(n), hist = new Uint32Array(256);
  for (let i = 0, p = 0; p < n; i += 4, p++) {
    const v = (54 * d[i] + 183 * d[i + 1] + 19 * d[i + 2]) >> 8;
    y[p] = v;
    hist[v]++;
  }
  // 바닥: 아래 0.2% 지점. 띠가 있으면 띠가 바닥이 되므로 띠를 먼저 찾는다
  let floor = 0;
  for (let acc = 0, lim = n * 0.002; floor < 255; floor++) { acc += hist[floor]; if (acc > lim) break; }
  const thr = floor <= LOW_MAX ? floor + LOW_SPAN : -1;
  const bar = new Uint8Array(n);
  if (thr >= 0) {
    const dark = (p) => y[p] <= thr;
    for (let r = 0; r < h; r++) {
      let k = 0;
      for (let x = 0; x < w; x++) k += dark(r * w + x);
      if (k >= w * 0.98) for (let x = 0; x < w; x++) bar[r * w + x] = 1;
    }
    for (let x = 0; x < w; x++) {
      let k = 0;
      for (let r = 0; r < h; r++) k += dark(r * w + x);
      if (k >= h * 0.98) for (let r = 0; r < h; r++) bar[r * w + x] = 1;
    }
  }
  const mask = new Uint8Array(n);
  let low = 0, high = 0, area = 0;
  for (let i = 0, p = 0; p < n; i += 4, p++) {
    if (bar[p]) continue;
    area++;
    if (d[i] >= HIGH || d[i + 1] >= HIGH || d[i + 2] >= HIGH) { mask[p] = 2; high++; }
    else if (thr >= 0 && y[p] <= thr) { mask[p] = 1; low++; }
  }
  return { mask, low: area ? low / area : 0, high: area ? high / area : 0, floor: floor / 255, bars: area < n };
}

/** 클리핑을 칠한 그림 (원본 d 는 그대로 둔다). */
export function paintClip(d, info, out) {
  out.set(d);
  const m = info.mask;
  for (let p = 0, i = 0; p < m.length; p++, i += 4) {
    if (!m[p]) continue;
    const [r, g, b] = m[p] === 1 ? [40, 110, 255] : [255, 48, 64];
    out[i] = (out[i] * 0.25 + r * 0.75) | 0;
    out[i + 1] = (out[i + 1] * 0.25 + g * 0.75) | 0;
    out[i + 2] = (out[i + 2] * 0.25 + b * 0.75) | 0;
  }
  return out;
}

function sizeCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return dpr;
}

// 밀도 → 밝기. 많이 겹친 곳이 하얗게 타지 않도록 로그로 누른다
function tone(acc, peak) {
  const k = 1 / Math.log1p(Math.max(peak * 0.35, 1));
  return (v) => Math.min(1, Math.log1p(v) * k);
}

function grid(cx, x0, y0, w, h, dpr, floor) {
  cx.lineWidth = 1;
  for (let p = 0; p <= 100; p += 10) {
    const y = Math.round(y0 + h - (p / 100) * h) + 0.5;
    cx.strokeStyle = p === 0 || p === 100 ? "rgba(255,255,255,.22)" : p === 50 ? "rgba(255,255,255,.13)" : "rgba(255,255,255,.06)";
    cx.beginPath(); cx.moveTo(x0, y); cx.lineTo(x0 + w, y); cx.stroke();
  }
  if (floor != null) {
    const y = Math.round(y0 + h - floor * h) + 0.5;
    cx.strokeStyle = "rgba(240,190,90,.75)";
    cx.setLineDash([4 * dpr, 3 * dpr]);
    cx.beginPath(); cx.moveTo(x0, y); cx.lineTo(x0 + w, y); cx.stroke();
    cx.setLineDash([]);
  }
}

function labels(cx, w, top, h, dpr, floor) {
  cx.font = `${9 * dpr}px system-ui, sans-serif`;
  cx.fillStyle = "rgba(255,255,255,.38)";
  cx.textBaseline = "middle";
  cx.fillText("100", 3 * dpr, top + 5 * dpr);
  cx.fillText("50", 3 * dpr, top + h / 2 - 5 * dpr);
  cx.fillText("0", 3 * dpr, top + h - 5 * dpr);
  if (floor != null) {
    cx.fillStyle = "rgba(240,190,90,.9)";
    cx.textAlign = "right";
    cx.fillText(`${(floor * 100).toFixed(1)}%`, w - 3 * dpr, top + h - floor * h - 7 * dpr);
    cx.textAlign = "left";
  }
}

function waveform(cx, img, x0, y0, w, h, chans, colors) {
  const cols = Math.max(1, Math.min(Math.round(w), img.w)), rows = Math.max(1, Math.round(h));
  const d = img.data, iw = img.w, ih = img.h;
  for (let c = 0; c < chans.length; c++) {
    const acc = new Float32Array(cols * rows);
    let peak = 0;
    for (let yy = 0; yy < ih; yy++) {
      for (let xx = 0; xx < iw; xx++) {
        const i = (yy * iw + xx) * 4;
        const v = chans[c] === "y" ? WY[0] * d[i] + WY[1] * d[i + 1] + WY[2] * d[i + 2] : d[i + chans[c]];
        const bx = ((xx * cols) / iw) | 0, by = rows - 1 - (((v / 255) * (rows - 1)) | 0);
        const q = by * cols + bx;
        if (++acc[q] > peak) peak = acc[q];
      }
    }
    const f = tone(acc, peak), id = cx.getImageData(x0, y0, cols, rows), o = id.data, col = colors[c];
    for (let q = 0; q < acc.length; q++) {
      if (!acc[q]) continue;
      const a = f(acc[q]), i = q * 4;
      o[i] = Math.min(255, o[i] + col[0] * a); o[i + 1] = Math.min(255, o[i + 1] + col[1] * a); o[i + 2] = Math.min(255, o[i + 2] + col[2] * a); o[i + 3] = 255;
    }
    cx.putImageData(id, x0, y0);
  }
}

// 벡터스코프는 2배로 키워 본다 (피부 · 저채도 화면이 가운데에 뭉치지 않게). 바깥 원 = 채도 50%
const VZ = 2;
function vectorscope(cx, img, w, h, dpr) {
  const s = Math.min(w, h) - 24 * dpr, r = s / 2, n = Math.max(32, Math.round(s)), acc = new Float32Array(n * n), d = img.data;
  const half = (n - 1) / 2;
  let peak = 0;
  for (let i = 0; i < d.length; i += 4) {
    const R = d[i] / 255, G = d[i + 1] / 255, B = d[i + 2] / 255, Y = WY[0] * R + WY[1] * G + WY[2] * B;
    const cb = (B - Y) / 1.8556, cr = (R - Y) / 1.5748;                 // −0.5 ~ 0.5
    const bx = Math.round(half + cb * 2 * VZ * half), by = Math.round(half - cr * 2 * VZ * half);
    if (bx < 0 || by < 0 || bx >= n || by >= n) continue;
    const q = by * n + bx;
    if (++acc[q] > peak) peak = acc[q];
  }
  const x0 = Math.round(w / 2 - n / 2), y0 = Math.round(h / 2 - n / 2), f = tone(acc, peak);
  const cxp = x0 + half, cyp = y0 + half;
  cx.lineWidth = 1;
  cx.strokeStyle = "rgba(255,255,255,.16)";
  cx.beginPath(); cx.arc(cxp, cyp, r, 0, Math.PI * 2); cx.stroke();
  cx.strokeStyle = "rgba(255,255,255,.08)";
  cx.beginPath(); cx.arc(cxp, cyp, r / 2, 0, Math.PI * 2); cx.moveTo(cxp - r, cyp); cx.lineTo(cxp + r, cyp); cx.moveTo(cxp, cyp - r); cx.lineTo(cxp, cyp + r); cx.stroke();
  const a = (SKIN_DEG * Math.PI) / 180;
  cx.strokeStyle = "rgba(240,190,90,.55)";
  cx.beginPath(); cx.moveTo(cxp, cyp); cx.lineTo(cxp + Math.cos(a) * r, cyp - Math.sin(a) * r); cx.stroke();
  const id = cx.getImageData(x0, y0, n, n), o = id.data;
  for (let q = 0; q < acc.length; q++) {
    if (!acc[q]) continue;
    const v = f(acc[q]), i = q * 4;
    o[i] = Math.min(255, o[i] + 205 * v); o[i + 1] = Math.min(255, o[i + 1] + 225 * v); o[i + 2] = Math.min(255, o[i + 2] + 210 * v); o[i + 3] = 255;
  }
  cx.putImageData(id, x0, y0);
  // 원색 방향 표시 (바깥 원 위, 실제 위치는 원 밖이다)
  cx.font = `${9 * dpr}px system-ui, sans-serif`;
  cx.textAlign = "center"; cx.textBaseline = "middle";
  cx.fillStyle = "rgba(255,255,255,.32)";
  for (const [t, rgb] of [["R", [1, 0, 0]], ["G", [0, 1, 0]], ["B", [0, 0, 1]], ["Y", [1, 1, 0]], ["C", [0, 1, 1]], ["M", [1, 0, 1]]]) {
    const Y = WY[0] * rgb[0] + WY[1] * rgb[1] + WY[2] * rgb[2], cb = (rgb[2] - Y) / 1.8556, cr = (rgb[0] - Y) / 1.5748, m = Math.hypot(cb, cr);
    cx.fillText(t, cxp + (cb / m) * (r + 7 * dpr), cyp - (cr / m) * (r + 7 * dpr));
  }
  cx.textAlign = "left";
  cx.fillText("×2", 4 * dpr, 9 * dpr);
}

/** mode: wave | parade | vector. img: {data, w, h}. floor: 블랙 바닥 목표 (0~1, 없으면 null). */
export function drawScope(cv, img, mode, floor = null) {
  const dpr = sizeCanvas(cv), w = cv.width, h = cv.height, cx = cv.getContext("2d", { willReadFrequently: true });
  cx.fillStyle = "#0d0d0d";
  cx.fillRect(0, 0, w, h);
  if (!img) return;
  if (mode === "vector") return vectorscope(cx, img, w, h, dpr);
  const pad = 2 * dpr, top = 4 * dpr, hh = h - 8 * dpr;
  if (mode === "parade") {
    const gap = 4 * dpr, pw = Math.floor((w - pad * 2 - gap * 2) / 3);
    const cols = [[255, 70, 70], [70, 235, 110], [90, 140, 255]];
    for (let c = 0; c < 3; c++) {
      const x0 = Math.round(pad + c * (pw + gap));
      grid(cx, x0, top, pw, hh, dpr, floor);
      waveform(cx, img, x0, Math.round(top), pw, hh, [c], [cols[c]]);
    }
  } else {
    grid(cx, pad, top, w - pad * 2, hh, dpr, floor);
    waveform(cx, img, Math.round(pad), Math.round(top), w - pad * 2, hh, ["y"], [[190, 225, 200]]);
  }
  labels(cx, w, top, hh, dpr, mode === "parade" ? null : floor);
}
