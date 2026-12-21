/* The tree-height app: upload, run on the local model server, show crowns coloured by height, table and downloads.
   Orthophoto: one image, one request.  Drone photos: a series of 2-20 photos runs in the background on the server; the
   page polls the job and then shows the trees, photo by photo (journal 445).  Journal 449: numbers are checked before
   the upload, the job id goes into the address at once (a reload follows a running series), a series can be cancelled,
   a stopped server is re-checked every 5 s, and the tables work from the keyboard. */
(() => {
  "use strict";
  const T = window.TVT, $ = (id) => document.getElementById(id), JOB_RE = /^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}([0-9a-f]{6})?$/;
  const MAX_PHOTOS = 20, HEALTH_RETRY_MS = 5000, POLL_MS = 1000, POLL_MISSES = 5;
  // input -> [form field, error code, lo, hi, error code when out of range]: the same ranges as the server
  const FIELDS = {
    gsd: ["gsd_m", "gsd_invalid", 0.01, 0.5, "pixel_size_out_of_range"],
    alt: ["altitude_m", "altitude_invalid", 2, 500],
    focal: ["focal_px", "focal_invalid", 100, 20000],
    "score-ortho": ["min_score", "score_invalid", 0.05, 0.95],
    "score-pair": ["min_score", "score_invalid", 0.05, 0.95],
  };
  let mode = "ortho", ready = false, busy = false, result = null, sel = null, sortKey = "id", sortDir = 1, img = null, cur = 0;
  let job = null, progress = null, lastError = null, healthTimer = 0;
  const files = { ortho: null, photos: [], cam: null }, images = new Map();

  // plasma-like ramp: heights 0-40 m stay visible over green vegetation
  const STOPS = [[0, [13, 8, 135]], [10, [126, 3, 168]], [20, [204, 71, 120]], [30, [248, 149, 64]], [40, [240, 249, 33]]];
  function color(h) {
    if (h == null || !isFinite(h)) return "rgb(150,150,150)";
    const x = Math.max(0, Math.min(40, h));
    for (let i = 1; i < STOPS.length; i++) {
      if (x <= STOPS[i][0]) {
        const [x0, c0] = STOPS[i - 1], [x1, c1] = STOPS[i], f = (x - x0) / (x1 - x0);
        return `rgb(${c0.map((v, k) => Math.round(v + f * (c1[k] - v))).join(",")})`;
      }
    }
    return "rgb(240,249,33)";
  }
  const fmt = (x, d) => (x == null || !isFinite(x)) ? "—" :
    new Intl.NumberFormat(T.lang === "en" ? "en-GB" : T.lang, { minimumFractionDigits: d, maximumFractionDigits: d }).format(x);
  const unit = (u) => ({ m: { ru: "м" }, ha: { ru: "га" }, s: { ru: "с" } }[u][T.lang] || u);
  const esc = (s) => String(s).replace(/[<>&"]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" }[c]));
  const byName = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
  const series = () => result && result.mode === "series";
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fail = (code, detail) => Object.assign(new Error(detail || ""), { code: code || "generic" });
  const readJson = (r) => r.json().catch(() => ({}));

  // ------------------------------------------------------------ server status
  async function health() {
    clearTimeout(healthTimer);
    const st = $("status");
    if (st.dataset.state === "checking") $("status-text").innerHTML = T.t("status_checking");
    let text;
    try {
      const j = await (await fetch("/api/health", { cache: "no-store" })).json();
      ready = !!j.ready;
      st.dataset.state = ready ? "ok" : "down";
      text = ready ? T.t("status_ok")(j.gpu || String(j.device).toUpperCase()) : T.t("err").model_missing;
      if (j.pair_models) {
        const selEl = $("pair-model");
        if (selEl) {
          let badHash = false;
          for (const opt of selEl.options) {
            const info = j.pair_models[opt.value];
            if (info) {
              opt.disabled = !info.available;
              if (info.sha256_ok === false) badHash = true;
            }
          }
          if (selEl.selectedOptions[0] && selEl.selectedOptions[0].disabled) {
            const avail = [...selEl.options].find((o) => !o.disabled);
            if (avail) selEl.value = avail.value;
          }
          if (ready && badHash) text += " " + T.t("err").model_changed;
        }
      } else if (ready && j.pair_model_sha256_ok === false) {
        text += " " + T.t("err").model_changed;
      }
    } catch (e) {
      ready = false; st.dataset.state = "down"; text = T.t("status_down");
    }
    $("status-text").innerHTML = text;
    if (!ready) healthTimer = setTimeout(health, HEALTH_RETRY_MS);  // the form turns on by itself once run_app.cmd is started
    updateRun();
  }

  // ------------------------------------------------------------ errors (kept as codes, so a language switch redraws them)
  function renderError() {
    const box = $("error");
    if (!lastError) { box.hidden = true; return; }
    const errs = T.t("err");
    box.innerHTML = errs[lastError.code] || (lastError.detail ? esc(lastError.detail) : errs.generic);
    box.hidden = false;
  }
  function showError(code, detail) { lastError = { code: code || "generic", detail }; renderError(); }
  function clearError() { lastError = null; renderError(); }

  // ------------------------------------------------------------ form
  function setMode(m) {
    mode = m;
    document.querySelectorAll(".modes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
    $("form-ortho").hidden = m !== "ortho"; $("form-pair").hidden = m !== "pair";
    renderGuide(); updateRun();
  }
  function renderGuide() {
    const ul = $("guide-list"); ul.replaceChildren();
    for (const s of T.t(mode === "ortho" ? "guide_ortho" : "guide_pair")) { const li = document.createElement("li"); li.textContent = s; ul.append(li); }
  }
  const photosOk = () => files.photos.length >= 2 && files.photos.length <= MAX_PHOTOS;
  function updateRun() {
    const have = mode === "ortho" ? !!files.ortho : photosOk();
    $("run").disabled = !ready || busy || !have;
  }
  function renderPhotoList() {
    const n = files.photos.length, box = $("photo-list");
    box.hidden = n === 0;
    if (!n) return;
    $("photo-count").textContent = photosOk() ? T.t("photos_count")(n) : T.t("photos_need");
    $("photo-count").style.color = photosOk() ? "" : "var(--bad)";
    const ol = $("photo-names"); ol.replaceChildren();
    for (const f of files.photos) { const li = document.createElement("li"); li.textContent = f.name; ol.append(li); }
  }
  function bindDrop(id, key) {
    const box = $(id), input = box.querySelector("input[type=file]"), name = box.querySelector(".file");
    input.addEventListener("change", () => {
      if (key === "photos") { files.photos = [...input.files].sort(byName); renderPhotoList(); }
      else { files[key] = input.files[0] || null; name.textContent = files[key] ? files[key].name : ""; }
      updateRun();
    });
    ["dragenter", "dragover"].forEach((ev) => box.addEventListener(ev, () => box.classList.add("over")));
    ["dragleave", "drop"].forEach((ev) => box.addEventListener(ev, () => box.classList.remove("over")));
  }
  // "0,05", "50 m", "914 px", "20 000": a number; null when empty, NaN when it is not a number
  function readNumber(id) {
    const v = $(id).value.trim().replace(/\s*(m|м|px)$/i, "").replace(/\s+/g, "").replace(",", ".");
    if (v === "") return null;
    return /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(v) ? Number(v) : NaN;
  }
  function addNumber(fd, id) {  // throws the field's error code before anything is uploaded
    const [name, code, lo, hi, rangeCode] = FIELDS[id], v = readNumber(id);
    if (v === null) return;
    if (!isFinite(v)) throw fail(code);
    if (v < lo || v > hi) throw fail(rangeCode || code);
    fd.append(name, String(v));
  }

  // ------------------------------------------------------------ running a job
  function stageText() {
    const st = progress;
    if (!st) return "";
    if (st === "upload") return T.t("prog_upload");
    if (st.stage === "detect") return T.t("prog_detect")(st.photo, st.photos);
    if (st.stage === "pair") return T.t("prog_pair")(st.pair, st.pairs, st.a, st.b);
    if (st.stage === "link") return T.t("prog_link");
    return T.t("prog_queue");
  }
  async function track(first, work) {  // progress line, timer and busy state around one job
    busy = true; progress = first; updateRun(); clearError(); $("progress").hidden = false;
    const t0 = Date.now(), tick = () => {
      const s = Math.round((Date.now() - t0) / 1000), txt = stageText();
      $("progress-text").textContent = txt ? txt + T.t("elapsed")(s) : T.t("running")(s);
    };
    tick(); const timer = setInterval(tick, 1000);
    try { return await work(); } finally {
      clearInterval(timer); busy = false; job = null; progress = null;
      $("progress").hidden = true; $("cancel").hidden = true; $("cancel").disabled = false; updateRun();
    }
  }
  function follow(id) {  // a series on the server: show the cancel button and poll until it ends
    job = id; $("cancel").hidden = false;
    return poll(id);
  }
  async function poll(id) {
    let misses = 0;
    for (;;) {
      await sleep(POLL_MS);
      let r;
      try { r = await fetch(`/api/jobs/${id}/status`, { cache: "no-store" }); } catch (e) {
        if (++misses >= POLL_MISSES) throw fail("network");
        continue;
      }
      misses = 0;
      if (r.status === 404) throw fail("expired");
      const st = await readJson(r);
      if (!r.ok) throw fail(st.error || "network", st.detail);
      if (st.state === "error") throw fail(st.error, st.detail);
      if (st.state === "done") return fetchResult(id);
      progress = st;
    }
  }
  async function fetchResult(id) {
    let r;
    try { r = await fetch(`/api/jobs/${id}/result.json`, { cache: "no-store" }); } catch (e) { throw fail("network"); }
    if (!r.ok) throw fail(r.status === 404 ? "expired" : "network");
    return r.json();
  }
  async function run() {
    if (busy) return;
    const m = mode, fd = new FormData();
    try {
      if (m === "ortho") { fd.append("file", files.ortho); addNumber(fd, "gsd"); addNumber(fd, "score-ortho"); }
      else {
        files.photos.forEach((f) => fd.append("photos", f, f.name));
        addNumber(fd, "alt"); addNumber(fd, "focal"); addNumber(fd, "score-pair");
        const modelSel = $("pair-model");
        if (modelSel && modelSel.value) fd.append("model", modelSel.value);
        if (files.cam) fd.append("camera", files.cam);
      }
    } catch (e) { showError(e.code); return; }
    try {
      const res = await track(m === "ortho" ? null : "upload", async () => {
        let r;
        try { r = await fetch(m === "ortho" ? "/api/ortho" : "/api/series", { method: "POST", body: fd }); } catch (e) { throw fail("network"); }
        const j = await readJson(r);
        if (!r.ok) throw fail(j.error, j.detail);
        if (m === "ortho") return j;
        setUrl(j.job); progress = j;  // a reload from here on follows the job
        return follow(j.job);
      });
      await show(res);
    } catch (e) {
      setUrl(result ? result.job : null);
      showError(e.code, e.message);
      if (e.code === "network") health();
    }
  }

  // ------------------------------------------------------------ results
  function setUrl(id) { try { history.replaceState(null, "", "/app" + (id ? "?job=" + id : "") + location.hash); } catch (e) {} }
  async function restore() {  // /app?job=<id>: show a finished result again or follow a series still running (reload, bookmark)
    const id = new URLSearchParams(location.search).get("job");
    if (!id) return;
    try {
      if (!JOB_RE.test(id)) throw fail("expired");
      let r;
      try { r = await fetch(`/api/jobs/${id}/status`, { cache: "no-store" }); } catch (e) { throw fail("network"); }
      if (r.status === 404) throw fail("expired");
      const st = await readJson(r);
      if (!r.ok) throw fail(st.error || "network", st.detail);
      if (st.state === "error") throw fail(st.error, st.detail);
      if (st.state !== "done") setMode("pair");
      await show(st.state === "done" ? await fetchResult(id) : await track(st, () => follow(id)));
    } catch (e) {
      result = null;
      if (e.code !== "network") setUrl(null);  // kept while the server is down: a reload after starting it works
      showError(e.code, e.message);
      $("error").scrollIntoView({ block: "center" });
    }
  }
  async function show(res) {
    result = res; sel = null; sortKey = "id"; sortDir = 1; cur = firstPhoto();
    setMode(result.mode === "ortho" ? "ortho" : "pair");
    try { await showResult(); } catch (e) { result = null; $("results").hidden = true; throw fail("expired"); }
    setUrl(result.job);
    const say = $("announce"); say.textContent = "";
    setTimeout(() => { say.textContent = T.t("res_ready"); }, 100);
  }
  function firstPhoto() {  // the photo with the most crowns
    if (!series()) return 0;
    let best = 0;
    result.photos.forEach((p, k) => { if (p.boxes.length > result.photos[best].boxes.length) best = k; });
    return best;
  }
  function loadImage(src) {
    if (images.has(src)) return Promise.resolve(images.get(src));
    return new Promise((ok, no) => { const i = new Image(); i.onload = () => { images.set(src, i); ok(i); }; i.onerror = no; i.src = src; });
  }
  const previewFile = () => series() ? result.photos[cur].preview : result.preview.file;
  const previewScale = () => series() ? result.photos[cur].scale : result.preview.scale;
  async function showPhoto() {
    img = await loadImage(`/api/jobs/${result.job}/${previewFile()}`);
    const c = $("view"); c.width = img.naturalWidth; c.height = img.naturalHeight;
    if (series()) {
      $("photo-label").textContent = T.t("photo_label")(cur + 1, result.photos.length);
      $("photo-name").textContent = result.photos[cur].name;
      $("photo-prev").disabled = cur === 0; $("photo-next").disabled = cur === result.photos.length - 1;
    }
    draw();
  }
  async function showResult() {
    $("results").hidden = false; renderResult(); await showPhoto();
    $("results").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }
  function chip(k, v) { return `<div class="chip"><span class="k">${k}</span><span class="v">${v}</span></div>`; }
  const treeById = () => new Map((result.trees || []).map((t) => [t.tree, t]));
  function renderResult() {
    if (!result) return;
    const s = result.summary || {}, m = (x) => `${fmt(x, 1)}<small>${unit("m")}</small>`;
    let chips = series() ? chip(T.t("chip_trees"), fmt(result.trees.length, 0)) : chip(T.t("chip_crowns"), fmt(s.n || 0, 0));
    chips += chip(T.t("chip_median"), m(s.median_m)) + chip(T.t("chip_p90"), m(s.p90_m)) + chip(T.t("chip_max"), m(s.max_m));
    if (result.mode === "ortho") chips += chip(T.t("chip_area"), `${fmt(result.image.area_ha, 1)}<small>${unit("ha")}</small>`);
    if (series()) chips += chip(T.t("chip_photos"), fmt(s.photos, 0)) + chip(T.t("chip_pairs"), `${fmt(s.pairs_ok, 0)}<small>/ ${fmt(s.pairs, 0)}</small>`);
    chips += chip(T.t("chip_time"), `${fmt(result.seconds, 0)}<small>${unit("s")}</small>`);
    $("chips").innerHTML = chips;
    $("model-name").textContent = `${T.t("model_label")}: ${result.model}`;
    const warn = T.t("warn");
    $("warnings").innerHTML = (result.warnings || []).map((w) => `<p>${warn[w] || esc(w)}</p>`).join("");
    const label = { "crowns.csv": "dl_csv", "crowns.geojson": "dl_geojson", "trees.csv": "dl_trees", "observations.csv": "dl_obs", "pairs.csv": "dl_pairs" };
    $("downloads").innerHTML = (result.files || []).map((f) => `<a href="/api/jobs/${result.job}/${f}" download>${T.t(label[f] || "dl_csv")}</a>`).join("");
    $("photo-nav").hidden = !series();
    $("pairs-wrap").hidden = !series();
    if (series()) renderPairs();
    renderTable();
  }
  function renderPairs() {
    const names = T.t("pair_status");
    const head = ["th_pair", "th_step", "th_base", "th_shift", "th_match", "th_status"].map((k) => `<th scope="col">${T.t(k)}</th>`).join("");
    const body = result.pairs.map((p) => {
      const ok = p.status === "ok", status = ok ? T.t("pair_ok") : (names[p.status] || esc(p.status));
      return `<tr><td>${p.a + 1} → ${p.b + 1}</td><td>${p.step}</td><td>${ok ? fmt(p.baseline_m, 1) : "—"}</td>` +
        `<td>${ok ? fmt(p.ground_disparity_px, 0) : "—"}</td><td>${ok ? fmt(p.n_matches, 0) : "—"}</td>` +
        `<td class="status"${p.reason ? ` title="${esc(p.reason)}"` : ""}>${status}</td></tr>`;
    }).join("");
    $("pairs").innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  }
  function columns() {
    if (series()) return [["id", T.t("th_tree")], ["height_m", T.t("th_h")], ["sd_m", T.t("th_sd")], ["n_photos", T.t("th_photos")],
      ["n_pairs", T.t("th_pairs")], ["flags", T.t("th_flags")]];
    return [["id", T.t("th_id")], ["height_m", T.t("th_h")], ["score", T.t("th_score")], ["crown_width_m", T.t("th_w")], ["flags", T.t("th_flags")]];
  }
  function rowsOf() {
    return series() ? result.trees.map((t) => ({ ...t, id: t.tree })) : result.crowns;
  }
  function flagOf(c) {
    if (series()) return c.height_m == null ? T.t("note_no_height") : "";
    return c.height_m == null ? T.t("note_no_window") : (c.edge ? T.t("flag_edge") : "");
  }
  function renderTable() {
    const cols = columns();
    const rows = rowsOf().slice().sort((a, b) => {
      const va = a[sortKey], vb = b[sortKey];
      if (va == null) return 1; if (vb == null) return -1;
      return (va > vb ? 1 : va < vb ? -1 : 0) * sortDir;
    });
    const head = cols.map(([k, n]) => k === "flags" ? `<th scope="col">${n}</th>` :
      `<th scope="col" aria-sort="${k === sortKey ? (sortDir > 0 ? "ascending" : "descending") : "none"}">` +
      `<button type="button" class="sort" data-k="${k}" aria-label="${esc(T.t("sort_by") + " " + n)}">${n}</button></th>`).join("");
    const body = rows.map((c) => {
      const flag = flagOf(c);
      const cells = cols.map(([k]) => {
        if (k === "id") return `<td><span class="sw" style="background:${color(c.height_m)}"></span>${c.id}</td>`;
        if (k === "flags") return `<td>${flag ? `<span class="flag">${flag}</span>` : ""}</td>`;
        const digits = k === "score" ? 2 : (k === "n_photos" || k === "n_pairs") ? 0 : 1;
        return `<td>${fmt(c[k], digits)}</td>`;
      }).join("");
      return `<tr data-id="${c.id}" tabindex="0"${c.id === sel ? ' class="sel"' : ""}>${cells}</tr>`;
    }).join("");
    $("table").innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  }
  function sortBy(k) {
    sortDir = k === sortKey ? -sortDir : (k === "id" ? 1 : -1); sortKey = k;
    renderTable();
    const b = document.querySelector(`#table button.sort[data-k="${k}"]`); if (b) b.focus();
  }
  function shownBoxes() {  // {id, x0..y1, h} of the boxes on the canvas, in image pixels
    if (!series()) return result.crowns.map((b) => ({ id: b.id, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1, h: b.height_m, score: b.score }));
    const trees = treeById();
    return result.photos[cur].boxes.map(([x0, y0, x1, y1, id]) => ({ id, x0, y0, x1, y1, h: trees.get(id).height_m, n: trees.get(id).n_photos }));
  }
  function draw() {
    const c = $("view"), ctx = c.getContext("2d"), s = previewScale();
    const lw = Math.max(1.5, 2 * c.width / Math.max(1, c.getBoundingClientRect().width));  // about 2 screen pixels
    ctx.drawImage(img, 0, 0);
    for (const b of shownBoxes()) {
      const x = b.x0 * s, y = b.y0 * s, w = (b.x1 - b.x0) * s, h = (b.y1 - b.y0) * s;
      if (b.id === sel) { ctx.lineWidth = lw * 3.2; ctx.strokeStyle = "#ffffff"; ctx.strokeRect(x, y, w, h); }
      ctx.lineWidth = b.id === sel ? lw * 1.8 : lw; ctx.strokeStyle = color(b.h);
      ctx.setLineDash(b.h == null ? [lw * 2, lw * 2] : []); ctx.strokeRect(x, y, w, h);
    }
    ctx.setLineDash([]);
  }
  function hit(ev) {
    const c = $("view"), r = c.getBoundingClientRect(), s = previewScale();
    const px = (ev.clientX - r.left) * c.width / r.width / s, py = (ev.clientY - r.top) * c.height / r.height / s;
    let best = null, area = Infinity;
    for (const b of shownBoxes()) {
      if (px >= b.x0 && px <= b.x1 && py >= b.y0 && py <= b.y1) { const a = (b.x1 - b.x0) * (b.y1 - b.y0); if (a < area) { area = a; best = b; } }
    }
    return best;
  }
  async function select(id, fromTable) {
    sel = id;
    if (series() && fromTable) {
      const t = treeById().get(id);
      if (t && !result.photos[cur].boxes.some((b) => b[4] === id)) { cur = t.photo; await showPhoto(); }
    }
    renderTable(); draw();
    const tr = document.querySelector(`#table tr[data-id="${id}"]`);
    if (tr) { if (fromTable) tr.focus({ preventScroll: true }); else tr.scrollIntoView({ block: "nearest" }); }
  }
  async function goPhoto(k) {
    if (!series() || k < 0 || k >= result.photos.length) return;
    cur = k; await showPhoto();
  }

  // ------------------------------------------------------------ wiring
  document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  bindDrop("drop-ortho", "ortho"); bindDrop("drop-photos", "photos"); bindDrop("drop-cam", "cam");
  $("run").addEventListener("click", run);
  $("cancel").addEventListener("click", async () => {
    if (!job) return;
    $("cancel").disabled = true;
    try { await fetch(`/api/jobs/${job}`, { method: "DELETE" }); } catch (e) { $("cancel").disabled = false; }
  });
  $("start-over").addEventListener("click", () => {
    result = null; sel = null; setUrl(null); clearError(); $("results").hidden = true; window.scrollTo({ top: 0 });
  });
  $("photo-prev").addEventListener("click", () => goPhoto(cur - 1));
  $("photo-next").addEventListener("click", () => goPhoto(cur + 1));
  $("table").addEventListener("click", (e) => {
    const b = e.target.closest("button.sort");
    if (b) { sortBy(b.dataset.k); return; }
    const tr = e.target.closest("tr[data-id]"); if (tr) select(+tr.dataset.id, true);
  });
  $("table").addEventListener("keydown", (e) => {  // a focused row: Enter or Space finds the tree on the photo
    if (e.target.matches("tr[data-id]") && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); select(+e.target.dataset.id, true); }
  });
  const view = $("view"), tip = $("tip");
  view.addEventListener("mousemove", (ev) => {
    if (!result) return;
    const b = hit(ev);
    if (!b) { tip.hidden = true; return; }
    const r = view.getBoundingClientRect(), h = b.h == null ? "—" : `${fmt(b.h, 1)} ${unit("m")}`;
    tip.textContent = series() ? T.t("tip_tree")(b.id, h, b.n) : T.t("tip")(b.id, h, fmt(b.score, 2));
    tip.style.left = `${ev.clientX - r.left}px`; tip.style.top = `${ev.clientY - r.top}px`; tip.hidden = false;
  });
  view.addEventListener("mouseleave", () => { tip.hidden = true; });
  view.addEventListener("click", (ev) => { if (!result) return; const b = hit(ev); if (b) select(b.id, false); });
  document.addEventListener("keydown", (e) => {  // arrows change the photo only when nothing else has the focus
    if (!series() || $("results").hidden) return;
    if (e.target !== document.body && !e.target.closest(".photo-nav")) return;
    if (e.key === "ArrowLeft") goPhoto(cur - 1);
    if (e.key === "ArrowRight") goPhoto(cur + 1);
  });

  T.onLang(() => {
    renderGuide(); renderPhotoList(); renderError(); health();
    if (result) { renderResult(); if (series()) showPhoto().catch(() => {}); }
  });
  T.chat(["what_upload", "pixel_size", "pair_requirements", "accuracy"]);
  T.apply(T.pick());
  setMode("ortho");
  restore();
})();
