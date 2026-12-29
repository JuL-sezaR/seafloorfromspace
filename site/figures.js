// The three new figures of the project page: error against distance, depths revealed in a test tile, and the Aegean
// Sea. Numbers: data/figures.js (made by site/build_figures.py from results/); the tile: data/soundings.js.
(function () {
"use strict";
var F = window.SEAFLOOR_FIGURES, H = window.seafloor;           // H: helpers shared with maps.js
var $ = function (s) { return document.querySelector(s); };
var num = function (v) { return Math.round(v).toLocaleString("en-US"); };

// ------------------------------------------------------------------------------------------ figure 1
(function distance() {
  var D = F.distance, KEYS = ["classical", "kriging", "ridge", "lgbm"];
  var NAME = { classical: "Classical method", kriging: "Kriging", ridge: "Ridge regression", lgbm: "LightGBM" };
  var MARK = { classical: "M0-4.5a4.5 4.5 0 1 0 .01 0z", kriging: "M0-5.5 5.5 0 0 5.5-5.5 0z", ridge: "M-4-4h8v8h-8z", lgbm: "M0-5.2 5.2 4h-10.4z" };
  var box = $("#distPlot"), range = $("#distRange"), W = 0, x, y, TOP = 12, LEFT = 46, HEIGHT = 340, BOTTOM = 46;
  var path = function (d, cls, extra) { return '<path class="' + cls + '" d="' + d + '"' + (extra || "") + "/>"; };
  var text = function (tx, ty, t, anchor) { return '<text x="' + tx + '" y="' + ty + '" text-anchor="' + (anchor || "middle") + '">' + t + "</text>"; };

  function draw() {
    W = box.clientWidth;
    var right = 14, n = D.km.length, base = HEIGHT - BOTTOM, s = "";
    x = function (i) { return LEFT + 10 + i * (W - LEFT - right - 20) / (n - 1); };
    y = function (v) { return base - v / 700 * (base - TOP); };
    for (var v = 0; v <= 700; v += 100) s += path("M" + LEFT + " " + y(v) + "H" + W, "grid") + text(LEFT - 8, y(v) + 4, v, "end");
    s += path("M" + LEFT + " " + base + "H" + W, "axis");
    D.km.forEach(function (km, i) { s += text(x(i), base + 18, km); });
    s += text(W / 2, base + 40, "Distance to the nearest training cell (km)");
    s += '<text transform="translate(11 ' + (TOP + base) / 2 + ') rotate(-90)" text-anchor="middle">Test RMSE (m)</text>';
    s += path("M" + x(+range.value) + " " + TOP + "V" + base, "now");
    KEYS.forEach(function (k) {
      var d = "", marks = "";
      D.rmse[k].forEach(function (v, i) {
        if (v === null) return;
        d += (d ? "L" : "M") + x(i) + " " + y(v);
        marks += path(MARK[k], "f-" + k, ' transform="translate(' + x(i) + " " + y(v) + ')' + (i === +range.value ? " scale(1.5)" : "") + '" stroke="#fff"');
      });
      s += path(d, "s-" + k) + marks;
    });
    box.innerHTML = '<svg height="' + HEIGHT + '" viewBox="0 0 ' + W + " " + HEIGHT + '" role="img" aria-label="Line chart of test error against distance for four methods. The numbers are in the table below.">' + s + "</svg>";
    range.style.marginLeft = x(0) - 8 + "px"; range.style.width = x(n - 1) - x(0) + 16 + "px";      // thumb under its column
  }
  function read() {
    var i = +range.value, km = D.km[i];
    var rows = KEYS.filter(function (k) { return D.rmse[k][i] !== null; }).sort(function (a, b) { return D.rmse[a][i] - D.rmse[b][i]; });
    $("#distRead").innerHTML = "<strong>" + (km ? "Nothing measured within " + km + " km: " : "Measurements right next to the test cells: ") + NAME[rows[0]] + " is the most accurate.</strong>" +
      rows.map(function (k) { return '<span><i class="key" style="background:var(--' + k + ')"></i>' + NAME[k] + " " + num(D.rmse[k][i]) + " m</span>"; }).join("");
    range.setAttribute("aria-valuetext", km + " kilometres");
  }
  function pick(e) {
    var r = box.getBoundingClientRect(), i = Math.round((e.clientX - r.left - x(0)) / (x(1) - x(0)));
    i = Math.min(D.km.length - 1, Math.max(0, i));
    if (i !== +range.value) { range.value = i; draw(); read(); }
  }
  range.addEventListener("input", function () { draw(); read(); });
  box.addEventListener("pointermove", pick); box.addEventListener("pointerdown", pick);
  $("#distTable").innerHTML = "<table><thead><tr><th scope='col'>Method</th>" + D.km.map(function (k) { return "<th scope='col'>" + k + " km</th>"; }).join("") + "</tr></thead><tbody>" +
    KEYS.map(function (k) { return "<tr><th scope='row'>" + NAME[k] + "</th>" + D.rmse[k].map(function (v) { return "<td>" + (v === null ? "–" : num(v)) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody></table>";
  new ResizeObserver(draw).observe(box); read();
})();

// ------------------------------------------------------------------------------------------ table 3 and figure 5
(function tables() {
  var S = F.soundings;
  $("#sndMean").innerHTML = [["Scattered points", S.scatter], ["One ship line", S.track]].map(function (r) {
    return "<tr><th scope='row'>" + r[0] + "</th>" + r[1].map(function (v) { return "<td>" + num(v) + "</td>"; }).join("") + "</tr>";
  }).join("");

  var A = F.aegean, top = Math.max.apply(null, A.clustered.concat(A.random, [A.bars.ridge]));
  var bar = function (label, v, cls) { return "<span>" + label + '</span><div><i class="' + (cls || "") + '" style="width:' + v / top * 100 + '%"></i></div><b>' + num(v) + " m</b>"; };
  $("#aegBars").innerHTML = bar("Ridge, trained off Africa", A.bars.ridge) + bar("Guessing the mean Aegean depth", A.bars.constant, "plain") +
    bar("LightGBM, trained off Africa", A.bars.lgbm, "alt") + bar("Ridge, trained in the Aegean", A.bars.local);
  var local = function (mode) { $("#aegLocal").innerHTML = A.ns.map(function (n, i) { return bar(num(n) + " local cells", A[mode][i]); }).join(""); };
  H.radios($("#aegMode"), [{ id: "random", html: "Cells scattered at random" }, { id: "clustered", html: "Cells in patches of 50" }], "random", local);
  local("random");
})();

// ------------------------------------------------------------------------------------------ figure 4
async function soundings(D) {
  var A = await H.unpack(D.packed), M = D.meta, range = $("#sndRange"), play = $("#sndPlay"), timer = 0;
  var lut = H.lut([[0, "#1f5fa8"], [.5, "#cfd4da"], [1, "#d9731a"]]), cache = {};
  var PANES = [["scatter", $("#sndScatter"), $("#sndScatterN")], ["track", $("#sndTrack"), $("#sndTrackN")]];
  function map(p, step) {
    var key = p + step, n = M.side * M.side;
    return cache[key] = cache[key] || H.picture(M.side, M.side, function (k, c) {
      var v = A[p][step * n + k];
      if (v === -32768) { c[0] = 241; c[1] = 243; c[2] = 245; } else H.pick(c, lut, (v * 10 + 600) / 1200, 1);
    });
  }
  function draw() {
    var step = +range.value, k = M.ks[step];
    PANES.forEach(function (pane) {
      var p = pane[0], cv = pane[1], v = H.sharp(cv), shown = M.shown[p][step], old = step ? M.shown[p][step - 1] : 0;
      v.c.imageSmoothingEnabled = false; v.c.drawImage(map(p, step), 0, 0, v.w, v.h);
      for (var i = 0; i < shown; i++) {                                        // earlier points fade, new ones stand out
        var fresh = i >= old, r = fresh ? (shown > 200 ? 2.2 : 3.8) : (shown > 200 ? 1.2 : 2.4);
        v.c.beginPath(); v.c.arc(A[p + "_x"][i] / 10000 * v.w, A[p + "_y"][i] / 10000 * v.h, r, 0, 7);
        v.c.fillStyle = fresh ? "#111" : "rgba(17,17,17,.45)"; v.c.fill();
        if (fresh) { v.c.strokeStyle = "#fff"; v.c.lineWidth = 1; v.c.stroke(); }
      }
      pane[2].innerHTML = num(M.rmse[p][step]) + " m<small>error on this tile" + (shown < k ? ", all " + num(shown) + " cells of the line used" : "") + "</small>";
    });
    $("#sndCount").textContent = num(k) + (k === 1 ? " depth revealed" : " depths revealed");
    range.setAttribute("aria-valuetext", k + " depths revealed");
  }
  function stop() { clearInterval(timer); timer = 0; play.textContent = "Play the steps"; }
  play.addEventListener("click", function () {
    if (timer) return stop();
    if (+range.value === M.ks.length - 1) range.value = 0;
    play.textContent = "Pause";
    timer = setInterval(function () { range.value = +range.value + 1; draw(); if (+range.value === M.ks.length - 1) stop(); }, 650);
  });
  range.addEventListener("input", function () { stop(); draw(); });
  $("#sndRamp").style.background = H.ramp(lut);
  new ResizeObserver(draw).observe($("#sndScatter")); draw();
}
H.when("figSoundings", "data/soundings.js", "SEAFLOOR_SOUNDINGS", soundings);

// ------------------------------------------------------------------------------------------ contents: where the reader is
(function contents() {
  var links = [].slice.call(document.querySelectorAll(".toc a")), secs = links.map(function (a) { return $(a.getAttribute("href")); }), asked = 0;
  function mark() {
    asked = 0; var now = 0;
    secs.forEach(function (s, i) { if (s.getBoundingClientRect().top < window.innerHeight * .35) now = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) now = secs.length - 1;
    links.forEach(function (a, i) { if (i === now) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
    var row = $(".toc ol"), a = links[now];                                     // narrow screens: keep it in the strip
    if (row.scrollWidth > row.clientWidth) row.scrollLeft = a.getBoundingClientRect().left - row.getBoundingClientRect().left + row.scrollLeft - 18;
  }
  function lengths() {                                                          // each rule is as long as its section
    var h = secs.map(function (s) { return s.offsetHeight; }), top = Math.max.apply(null, h);
    links.forEach(function (a, i) { a.style.setProperty("--len", Math.max(6, h[i] / top * 100) + "%"); });
    mark();
  }
  window.addEventListener("scroll", function () { if (!asked) asked = requestAnimationFrame(mark); }, { passive: true });
  new ResizeObserver(lengths).observe($("#main"));
})();
})();
