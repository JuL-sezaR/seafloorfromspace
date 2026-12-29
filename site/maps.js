// The two maps of the project page: the slider between two methods (#compare) and the map of the whole area (#map).
// Data: site/data/*.js, made by site/build_data.py. Colours and shading follow demo/viewer.html.
(function () {
"use strict";
var NODATA = -32768, LAND = 1, SHIPS = 2, OUTSIDE = 4, SPAN = 1000;      // difference colours: -SPAN to +SPAN metres
var LANDC = [205, 208, 212], EMPTY = [240, 242, 244], AMBER = [242, 160, 61];
var $ = function (s) { return document.querySelector(s); };
var clamp = function (v, a, b) { return Math.min(b, Math.max(a, v)); };
var num = function (v) { return (v < 0 ? "−" : "") + Math.abs(Math.round(v)).toLocaleString("en-US"); };
var signed = function (v) { return (Math.round(v) > 0 ? "+" : "") + num(v) + " m"; };
var place = function (lat, lon) { return lat.toFixed(2) + "°N, " + Math.abs(lon).toFixed(2) + "°W"; };

function lut(stops) {
  var out = new Uint8Array(768), rgb = function (h) { return [1, 3, 5].map(function (i) { return parseInt(h.slice(i, i + 2), 16); }); };
  for (var i = 0, k = 0; i < 256; i++) {
    var t = i / 255; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    var u = clamp((t - stops[k][0]) / (stops[k + 1][0] - stops[k][0]), 0, 1), a = rgb(stops[k][1]), b = rgb(stops[k + 1][1]);
    for (var c = 0; c < 3; c++) out[3 * i + c] = a[c] + (b[c] - a[c]) * u;
  }
  return out;
}
var OCEAN = lut([[0, "#0e2250"], [.385, "#173f87"], [.615, "#2468ad"], [.846, "#4aa6cf"], [.969, "#8fd3dc"], [1, "#d3f0f2"]]);
var DIVERGE = lut([[0, "#0d3b78"], [.25, "#3f86c6"], [.5, "#f4f1ec"], [.75, "#e08a35"], [1, "#8f3d06"]]);
var ramp = function (L) { var s = []; for (var i = 0; i <= 8; i++) { var k = Math.round(i / 8 * 255) * 3; s.push("rgb(" + L[k] + "," + L[k + 1] + "," + L[k + 2] + ")"); } return "linear-gradient(90deg," + s.join(",") + ")"; };

async function unpack(spec) {
  var bin = Uint8Array.from(atob(spec.data), function (c) { return c.charCodeAt(0); });
  var buf = await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer(), out = {};
  spec.layout.forEach(function (l) { var T = l.dtype === "uint8" ? Uint8Array : Int16Array; out[l.name] = new T(buf, l.offset, l.bytes / T.BYTES_PER_ELEMENT); });
  return out;
}
function picture(W, H, colour) {                       // colour(k, out) fills out[0..2]
  var img = new ImageData(W, H), d = img.data, c = [0, 0, 0], cv = document.createElement("canvas");
  for (var k = 0; k < W * H; k++) { colour(k, c); d[4 * k] = c[0]; d[4 * k + 1] = c[1]; d[4 * k + 2] = c[2]; d[4 * k + 3] = 255; }
  cv.width = W; cv.height = H; cv.getContext("2d").putImageData(img, 0, 0); return cv;
}
function put(c, a) { c[0] = a[0]; c[1] = a[1]; c[2] = a[2]; }
function pick(c, L, t, s) { var i = Math.round(clamp(t, 0, 1) * 255) * 3; c[0] = L[i] * s; c[1] = L[i + 1] * s; c[2] = L[i + 2] * s; }
function radios(box, items, chosen, change) {          // buttons that behave like a radio group, arrow keys included
  items.forEach(function (it) { var b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "radio"); b.innerHTML = it.html; if (it.label) b.setAttribute("aria-label", it.label); if (it.style) b.style.cssText = it.style; b.addEventListener("click", function () { set(it.id); }); box.appendChild(b); it.b = b; });
  function set(id, quiet) { chosen = id; items.forEach(function (it) { var on = it.id === id; it.b.setAttribute("aria-checked", on); it.b.tabIndex = on ? 0 : -1; }); if (!quiet) change(id); }
  box.addEventListener("keydown", function (e) { var s = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (!s) return; e.preventDefault(); var i = items.findIndex(function (it) { return it.id === chosen; }), n = items[(i + s + items.length) % items.length]; set(n.id); n.b.focus(); });
  set(chosen, true); return set;
}
function sharp(canvas) { var r = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1, w = Math.round(r.width * d), h = Math.round(r.height * d); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } var c = canvas.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); return { c: c, w: r.width, h: r.height }; }

// ------------------------------------------------------------------------------------------ slider between two methods
async function compare(D) {
  var A = await unpack(D.packed), M = D.meta, ref = "ship", idx = 0, cut = .5, cache = {}, canvas = $("#cmpCanvas"), box = $("#cmpStage"), grip = $("#cmpGrip"), at = null;
  M.tiles.forEach(function (t, k) { if (t.ship.n > M.tiles[idx].ship.n) idx = k; });
  var get = function (n) { return A["t" + idx + "_" + n]; };

  var ext = M.extent, OH = M.overview[0], OW = M.overview[1], ov = picture(OW, OH, function (k, c) { if (A.overview_flags[k] & LAND) put(c, LANDC); else if (A.overview[k] === NODATA) put(c, EMPTY); else pick(c, OCEAN, (A.overview[k] * 10 + 6500) / 6500, 1); });
  ov.setAttribute("aria-hidden", "true"); $("#cmpLocator").appendChild(ov);
  radios($("#cmpTiles"), M.tiles.map(function (t, k) {
    return { id: k, html: "", label: "Test tile " + t.lat + "°N, " + -t.lon + "°W", style: "left:" + (t.lon - ext[0]) / (ext[1] - ext[0]) * 100 + "%;top:" + (ext[3] - t.lat - 2) / (ext[3] - ext[2]) * 100 + "%;width:" + 200 / (ext[1] - ext[0]) + "%;height:" + 200 / (ext[3] - ext[2]) + "%" };
  }), idx, function (k) { idx = k; at = null; cut = .5; show(); });
  radios($("#cmpMode"), [{ id: "ship", html: "Error against ship measurements" }, { id: "gebco", html: "Difference to GEBCO" }], ref, function (id) { ref = id; show(); });

  function layers() {
    var key = idx + ref; if (cache[key]) return cache[key];
    var t = M.tiles[idx], R = get(ref === "ship" ? "truth" : "gebco");
    return cache[key] = ["classical", "mlp"].map(function (n) { var P = get(n); return picture(t.cols, t.rows, function (k, c) { if (P[k] === NODATA) put(c, LANDC); else if (R[k] === NODATA) put(c, EMPTY); else pick(c, DIVERGE, (P[k] - R[k]) * 10 / (2 * SPAN) + .5, 1); }); });
  }
  function draw() {
    var v = sharp(canvas), L = layers(), x = cut * v.w; v.c.imageSmoothingEnabled = true; v.c.imageSmoothingQuality = "high";
    v.c.drawImage(L[1], 0, 0, v.w, v.h); v.c.save(); v.c.beginPath(); v.c.rect(0, 0, x, v.h); v.c.clip(); v.c.drawImage(L[0], 0, 0, v.w, v.h); v.c.restore();
    grip.style.left = cut * 100 + "%"; $("#cmpLeft").style.opacity = cut < .22 ? 0 : 1; $("#cmpRight").style.opacity = cut > .78 ? 0 : 1; $("#cmpRange").value = Math.round(cut * 100);
  }
  function read() {
    var t = M.tiles[idx], text = "Move over the map to read single values.";
    if (at) {
      var k = Math.min(t.rows - 1, Math.floor(at[1] * t.rows)) * t.cols + Math.min(t.cols - 1, Math.floor(at[0] * t.cols)), c = get("classical")[k], m = get("mlp")[k], r = get(ref === "ship" ? "truth" : "gebco")[k], w = place(t.lat + 2 - at[1] * 2, t.lon + at[0] * 2);
      if (c === NODATA) text = w + ": land"; else if (r === NODATA) text = w + ": no ship measurement here";
      else text = w + ": " + (ref === "ship" ? "measured " : "GEBCO ") + num(r * 10) + " m, classical " + signed((c - r) * 10) + ", Ridge + MLP " + signed((m - r) * 10);
    }
    $("#cmpRead").textContent = text;
  }
  function show() {
    var t = M.tiles[idx], top = Math.max(t[ref].classical, t[ref].mlp, M.all[ref].classical), bars = function (v) { return [["Classical method", v.classical, "#c77700"], ["Ridge + MLP", v.mlp, "#b3261e"]].map(function (b) { return '<div class="bar"><span>' + b[0] + "</span><b>" + num(b[1]) + ' m</b><i style="width:' + b[1] / top * 100 + "%;background:" + b[2] + '"></i></div>'; }).join(""); };
    $("#cmpNumbers").innerHTML = "<h3>" + (ref === "ship" ? "Test RMSE" : "RMS difference to GEBCO") + "</h3><p>This tile (" + t.lat + "–" + (t.lat + 2) + "°N, " + -(t.lon + 2) + "–" + -t.lon + "°W)</p>" + bars(t[ref]) + "<p>All " + M.tiles.length + " tiles</p>" + bars(M.all[ref]);
    $("#cmpNote").textContent = ref === "ship" ? "Prediction minus ship measurement, shown only where ships measured." : "Prediction minus GEBCO_2026. GEBCO contains ship measurements in some places and is itself predicted in others, so this difference is not the error of the model.";
    read(); draw();
  }
  var move = function (e) { var r = canvas.getBoundingClientRect(); return [clamp((e.clientX - r.left) / r.width, 0, .9999), clamp((e.clientY - r.top) / r.height, 0, .9999)]; }, held = false;
  box.addEventListener("pointerdown", function (e) { if (e.button) return; held = true; box.setPointerCapture(e.pointerId); at = move(e); cut = at[0]; read(); draw(); });
  box.addEventListener("pointermove", function (e) { at = move(e); if (held) { cut = at[0]; draw(); } read(); });
  ["pointerup", "pointercancel"].forEach(function (n) { box.addEventListener(n, function () { held = false; }); });
  box.addEventListener("pointerleave", function () { if (!held) { at = null; read(); } });
  $("#cmpRange").addEventListener("input", function (e) { cut = e.target.value / 100; draw(); });
  $("#cmpRamp").style.background = ramp(DIVERGE);
  new ResizeObserver(draw).observe(box); show();
}

// ------------------------------------------------------------------------------------------ map of the whole area
async function area(D) {
  var A = await unpack(D.packed), M = D.meta, H = M.shape[0], W = M.shape[1], ext = M.extent, canvas = $("#mapCanvas"), stage = $("#mapStage"), layer = "depth", ships = false, img = null;
  var z = 1, cx = W / 2, cy = H / 2, hover = null, pin = null, asked = 0;            // zoom (1 = whole map) and centre in grid cells
  var shade = (function () {
    var out = new Float32Array(W * H).fill(1), P = A.pred, dx = (ext[1] - ext[0]) / W * 111320 * Math.cos(.375), dy = (ext[3] - ext[2]) / H * 111320, a = 35 * Math.PI / 180, l = Math.cos(a) * Math.SQRT1_2, lz = Math.sin(a);
    for (var i = 1; i < H - 1; i++) for (var j = 1; j < W - 1; j++) { var k = i * W + j, c = P[k]; if (c === NODATA) continue; var g = function (q) { return P[q] === NODATA ? c : P[q]; }, gx = 100 * (g(k + 1) - g(k - 1)) / (2 * dx), gy = 100 * (g(k - W) - g(k + W)) / (2 * dy); out[k] = clamp(.4 + .6 * (gx * l - gy * l + lz) / Math.sqrt(gx * gx + gy * gy + 1) / lz, .35, 1.45); }
    return out;
  })();
  function paint() {
    img = picture(W, H, function (k, c) {
      var f = A.flags[k], p = A.pred[k]; if (f & LAND) return put(c, LANDC); if (p === NODATA) return put(c, EMPTY);
      if (layer === "gebco") pick(c, DIVERGE, (p - A.gebco[k]) * 10 / (2 * SPAN) + .5, 1);
      else if (layer === "inputs" && (f & OUTSIDE)) { var s = clamp(shade[k], .7, 1.1); c[0] = Math.min(255, AMBER[0] * s); c[1] = AMBER[1] * s; c[2] = AMBER[2] * s; }
      else { pick(c, OCEAN, (p * 10 + 6500) / 6500, shade[k]); }
      if (ships && (f & SHIPS)) { if (layer === "gebco") { c[0] *= .45; c[1] *= .45; c[2] *= .45; } else { c[0] += (255 - c[0]) * .6; c[1] += (255 - c[1]) * .6; c[2] += (255 - c[2]) * .6; } }
    });
  }
  function view() { var r = stage.getBoundingClientRect(), s = r.width / W * z, hw = r.width / 2 / s, hh = r.height / 2 / s; cx = hw * 2 >= W ? W / 2 : clamp(cx, hw, W - hw); cy = hh * 2 >= H ? H / 2 : clamp(cy, hh, H - hh); return { s: s, x: r.width / 2 - cx * s, y: r.height / 2 - cy * s, w: r.width, h: r.height, r: r }; }
  function draw() {
    asked = 0; var v = view(), q = sharp(canvas), c = q.c; c.imageSmoothingEnabled = v.s < 3; c.imageSmoothingQuality = "high"; c.drawImage(img, v.x, v.y, W * v.s, H * v.s);
    c.font = "12px Archivo,system-ui,sans-serif"; c.lineJoin = "round";
    var line = function (x0, y0, x1, y1, t, tx, ty) { c.strokeStyle = "rgba(255,255,255,.28)"; c.lineWidth = 1; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); c.strokeStyle = "rgba(255,255,255,.85)"; c.lineWidth = 3; c.strokeText(t, tx, ty); c.fillStyle = "#363636"; c.fillText(t, tx, ty); };
    var step = z > 6 ? 1 : z > 2.5 ? 2 : 5, i, p;
    for (i = Math.ceil(ext[0] / step) * step; i < ext[1]; i += step) { p = v.x + (i - ext[0]) / (ext[1] - ext[0]) * W * v.s; if (p > 30 && p < v.w - 50) line(p, 0, p, v.h, -i + "°W", p + 4, v.h - 8); }
    for (i = Math.ceil(ext[2] / step) * step; i < ext[3]; i += step) { p = v.y + (ext[3] - i) / (ext[3] - ext[2]) * H * v.s; if (p > 20 && p < v.h - 30) line(0, p, v.w, p, i + "°N", 6, p - 5); }
    var m = pin || hover; if (m) { var x = v.x + m[0] * v.s, y = v.y + m[1] * v.s; [["#14202f", 4.5], ["#fff", 2]].forEach(function (o) { c.strokeStyle = o[0]; c.lineWidth = o[1]; c.beginPath(); c.arc(x, y, 7, 0, 7); c.stroke(); }); }
    $("#mapIn").disabled = z >= 16; $("#mapOut").disabled = $("#mapReset").disabled = z <= 1;
  }
  function ask() { if (!asked) asked = requestAnimationFrame(draw); }
  function zoom(k, px, py) { var v = view(), gx = (px - v.x) / v.s, gy = (py - v.y) / v.s; z = clamp(z * k, 1, 16); var s = v.w / W * z; cx = gx + (v.w / 2 - px) / s; cy = gy + (v.h / 2 - py) / s; ask(); }
  function cell(e) { var v = view(), x = (e.clientX - v.r.left - v.x) / v.s, y = (e.clientY - v.r.top - v.y) / v.s; return x < 0 || y < 0 || x >= W || y >= H ? null : [x, y]; }
  function read() {
    var m = pin || hover, out = $("#mapRead"); if (!m) { out.innerHTML = "<h3>Depth at a point</h3><p>Move over the sea, or click to keep a point.</p>"; return; }
    var k = Math.floor(m[1]) * W + Math.floor(m[0]), f = A.flags[k], p = A.pred[k] * 10, h = "<h3>" + place(ext[3] - m[1] / H * (ext[3] - ext[2]), ext[0] + m[0] / W * (ext[1] - ext[0])) + "</h3>";
    if (f & LAND) h += "<p>Land</p>"; else if (A.pred[k] === NODATA) h += "<p>No prediction, since an input is missing here.</p>";
    else h += "<dl><dt>Predicted depth</dt><dd><b>" + num(p) + " m</b></dd><dt>Nominal 90% interval</dt><dd>± " + num(A.half[k]) + " m</dd><dt>GEBCO_2026</dt><dd>" + num(A.gebco[k] * 10) + " m</dd><dt>Prediction minus GEBCO</dt><dd>" + signed(p - A.gebco[k] * 10) + "</dd><dt>Nearest ship measurement</dt><dd>" + (f & SHIPS ? "here" : A.dist[k] + " km") + "</dd><dt>Inputs</dt><dd>" + (f & OUTSIDE ? "unlike the training data" : "like the training data") + "</dd></dl>";
    if (pin) h += '<button type="button" class="link" id="mapUnpin">Release the point</button>'; out.innerHTML = h; if (pin) $("#mapUnpin").onclick = function () { pin = null; read(); ask(); };
  }
  function legend() {
    $("#mapLegend").innerHTML = layer === "depth" ? '<div class="ramp" style="background:' + ramp(OCEAN) + '"></div><div class="ticks"><span>−6,500 m</span><span>0 m</span></div>'
      : layer === "gebco" ? '<div class="ramp" style="background:' + ramp(DIVERGE) + '"></div><div class="ticks"><span>−1,000 m<br>deeper</span><span>0</span><span>+1,000 m<br>shallower</span></div>'
      : '<p><i class="key" style="background:rgb(' + AMBER + ')"></i>Inputs unlike the training data (' + (M.share_outside * 100).toFixed(0) + "% of the sea). The prediction is less reliable there.</p>";
  }
  radios($("#mapLayers"), [{ id: "depth", html: "Predicted depth" }, { id: "gebco", html: "Difference to GEBCO" }, { id: "inputs", html: "Unfamiliar inputs" }], layer, function (id) { layer = id; paint(); legend(); ask(); });
  $("#mapShips").addEventListener("change", function (e) { ships = e.target.checked; paint(); ask(); });
  var mid = function (k) { return function () { var r = stage.getBoundingClientRect(); zoom(k, r.width / 2, r.height / 2); }; };
  $("#mapIn").onclick = mid(1.6); $("#mapOut").onclick = mid(1 / 1.6); $("#mapReset").onclick = function () { z = 1; ask(); };
  var tip = 0; function hint(t) { var h = $("#mapHint"); h.textContent = t; h.classList.add("on"); clearTimeout(tip); tip = setTimeout(function () { h.classList.remove("on"); }, 1300); }
  canvas.addEventListener("wheel", function (e) { if (!e.ctrlKey && !e.metaKey) { hint("Hold Ctrl (⌘ on a Mac) and scroll to zoom"); return; } e.preventDefault(); var r = canvas.getBoundingClientRect(); zoom(Math.exp(-clamp(e.deltaY, -120, 120) * .003), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  var drag = null;
  canvas.addEventListener("pointerdown", function (e) { if (e.button || !e.isPrimary) return; drag = { x: e.clientX, y: e.clientY, cx: cx, cy: cy, moved: false }; if (e.pointerType === "mouse") canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", function (e) {
    if (e.pointerType !== "mouse") return;
    if (drag) { var dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true; if (drag.moved) { var s = view().s; cx = drag.cx - dx / s; cy = drag.cy - dy / s; canvas.style.cursor = "grabbing"; } }
    hover = cell(e); if (!pin) read(); ask();
  });
  canvas.addEventListener("pointerup", function (e) { canvas.style.cursor = ""; if (drag && !drag.moved && Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) < 9) { pin = cell(e); read(); ask(); } drag = null; });
  canvas.addEventListener("pointercancel", function () { drag = null; });
  canvas.addEventListener("pointerleave", function () { hover = null; if (!pin) read(); ask(); });
  canvas.addEventListener("dblclick", function (e) { var r = canvas.getBoundingClientRect(); zoom(2, e.clientX - r.left, e.clientY - r.top); });
  canvas.addEventListener("keydown", function (e) { var s = 60 / view().s, m = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s] }[e.key]; if (m && z > 1) { cx += m[0]; cy += m[1]; ask(); } else if (e.key === "+" || e.key === "=") $("#mapIn").click(); else if (e.key === "-") $("#mapOut").click(); else return; e.preventDefault(); });
  // phone: one finger scrolls the page, two fingers move and zoom the map
  var two = null, pair = function (e) { var a = e.touches[0], b = e.touches[1], r = canvas.getBoundingClientRect(); return { d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), x: (a.clientX + b.clientX) / 2 - r.left, y: (a.clientY + b.clientY) / 2 - r.top }; };
  canvas.addEventListener("touchstart", function (e) { two = e.touches.length === 2 ? pair(e) : null; if (two) { drag = null; e.preventDefault(); } }, { passive: false });
  canvas.addEventListener("touchmove", function (e) { if (e.touches.length !== 2 || !two) { return; } e.preventDefault(); var n = pair(e), s = view().s; cx -= (n.x - two.x) / s; cy -= (n.y - two.y) / s; zoom(n.d / two.d, n.x, n.y); two = n; }, { passive: false });
  canvas.addEventListener("touchend", function () { two = null; });
  paint(); legend(); read(); new ResizeObserver(draw).observe(stage);
}

// ------------------------------------------------------------------------------------------ load each map when it comes near
function when(id, file, name, run) {
  var root = document.getElementById(id), wait = root.querySelector(".wait");
  var fail = function (e) { if (e) console.error(e); wait.hidden = false; wait.textContent = "This figure could not be loaded. It needs a current version of Chrome, Edge, Firefox or Safari."; };
  var seen = new IntersectionObserver(function (es) {
    if (!es.some(function (e) { return e.isIntersecting; })) return; seen.disconnect();
    var s = document.createElement("script"); s.src = file; s.onerror = function () { fail(); };
    s.onload = function () { run(window[name]).then(function () { delete window[name]; wait.hidden = true; }, fail); }; document.body.appendChild(s);
  }, { rootMargin: "900px" });
  seen.observe(root);
}
window.seafloor = { unpack: unpack, picture: picture, lut: lut, pick: pick, ramp: ramp, radios: radios, sharp: sharp, when: when };
when("compare", "data/compare.js", "SEAFLOOR_COMPARE", compare);
when("map", "data/map.js", "SEAFLOOR_MAP", area);
})();
