// The phone's copy of src/data.py's letterbox, so that the network sees on the phone what it saw in training:
// the photograph in grey (ITU-R 601 luma, as OpenCV's grey conversion), shrunk by area averaging (OpenCV's
// INTER_AREA: every output pixel is the mean of the source pixels it covers, fractions included) to be as
// large as fits the square canvas, centred on mid-grey (128), as float32 in [0, 1].
// One difference stays: training read a 1024 px copy that src/prepare.py made with PIL (Lanczos, JPEG 95);
// here the photograph is shrunk in one step. scripts/phone_parity.py measures what that changes.
(function (root) {
  "use strict";
  const GREY = 128;

  // Python's round(): halves to even, so the fitted size matches src/data.py's fit() exactly.
  function pyRound(x) {
    const r = Math.round(x);
    return Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }

  // RGBA bytes (canvas getImageData) -> grey Float32Array of n pixels, rounded to whole grey levels.
  function toGrey(rgba, n) {
    const g = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      g[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]);
    }
    return g;
  }

  // For each of m outputs along an axis of n source pixels: the first source pixel and the weights of the
  // source pixels it covers (fractional at both ends), summing to 1.
  function coverage(n, m) {
    const s = n / m, out = [];
    for (let o = 0; o < m; o++) {
      const a = o * s, b = Math.min((o + 1) * s, n);
      const i0 = Math.floor(a), i1 = Math.min(Math.ceil(b - 1e-9), n);
      const w = [];
      for (let i = i0; i < i1; i++) w.push((Math.min(b, i + 1) - Math.max(a, i)) / s);
      out.push([i0, w]);
    }
    return out;
  }

  // Area averaging from w x h to nw x nh (both smaller or equal), rows then columns, rounded to grey levels.
  function areaResize(src, w, h, nw, nh) {
    const cx = coverage(w, nw), cy = coverage(h, nh);
    const tmp = new Float32Array(h * nw);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < nw; x++) {
        const [i0, wt] = cx[x];
        let v = 0;
        for (let k = 0; k < wt.length; k++) v += src[row + i0 + k] * wt[k];
        tmp[y * nw + x] = v;
      }
    }
    const out = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      const [j0, wt] = cy[y];
      for (let x = 0; x < nw; x++) {
        let v = 0;
        for (let k = 0; k < wt.length; k++) v += tmp[(j0 + k) * nw + x] * wt[k];
        out[y * nw + x] = Math.min(255, Math.max(0, Math.round(v)));
      }
    }
    return out;
  }

  // Grey w x h -> the network's input: Float32Array size * size in [0, 1], and the fitted size.
  function letterbox(grey, w, h, size) {
    const s = Math.min(size / h, size / w);
    const nw = pyRound(w * s), nh = pyRound(h * s);
    if (s > 1) throw new Error(`the photograph (${w} x ${h}) is smaller than the canvas (${size} px)`);
    const im = s === 1 ? grey : areaResize(grey, w, h, nw, nh);
    const out = new Float32Array(size * size).fill(GREY / 255);
    const top = Math.floor((size - nh) / 2), left = Math.floor((size - nw) / 2);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) out[(top + y) * size + left + x] = im[y * nw + x] / 255;
    }
    return { input: out, width: nw, height: nh };
  }

  const api = { GREY, pyRound, toGrey, coverage, areaResize, letterbox };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Preprocess = api;
})(typeof self !== "undefined" ? self : this);
