
(function () {
  "use strict";

  const API_ENDPOINT = "/api/analyze";

  const ALLOWED_TYPES = ["image/jpeg", "image/png", "video/mp4"];
  const MAX_BYTES = 50 * 1024 * 1024; // 50 MB (must match MAX_UPLOAD_BYTES in config.py)

  const $ = (id) => document.getElementById(id);
  const drop = $("drop"), input = $("file"), stage = $("stage");
  const goBtn = $("go"), clearBtn = $("clear"), note = $("note"), result = $("res");

  let selectedFile = null;
  let previewUrl = null;

  /* ---------- Backend call ---------- */

  async function analyzeFile(file) {
    const body = new FormData();
    body.append("file", file);
    let response;
    try {
      response = await fetch(API_ENDPOINT, { method: "POST", body });
    } catch (e) {
      throw new Error("Could not reach the analysis server. Is Flask running?");
    }
    let data = null;
    try { data = await response.json(); } catch (e) { /* non-JSON error */ }
    if (!response.ok) {
      throw new Error((data && data.error) || "Server error (" + response.status + ").");
    }
    return data;
  }

  /* ---------- UI helpers ---------- */

  function say(text, isError) {
    note.textContent = text;
    note.className = isError ? "err" : "";
  }

  function releasePreview() {
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  }

  const pct = (v, d) => (v * 100).toFixed(d === undefined ? 1 : d) + "%";

  // Only render images the server produced as base64 PNG/JPEG data URIs.
  function figure(uri, caption, cls) {
    if (!/^data:image\/(png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(uri || "")) return null;
    const f = document.createElement("figure");
    if (cls) f.className = cls;
    const img = document.createElement("img");
    img.src = uri;
    img.alt = caption;
    const cap = document.createElement("figcaption");
    cap.textContent = caption;
    f.append(img, cap);
    return f;
  }

  function span(text) {
    const s = document.createElement("span");
    s.textContent = text;
    return s;
  }

  function showResult(r) {
    const m = r.model, fx = r.forensics || {};

    // Verdict + score: straight from the model response.
    const verdict = $("verdict");
    verdict.textContent = m.label;
    verdict.className = "verdict " + (m.label === "Fake" ? "is-fake" : "is-real");
    $("score").textContent = pct(m.confidence) + " confidence · " +
      pct(m.fake_probability) + " fake / " + pct(m.real_probability) + " real";

    // Meter: needle at fake probability, colour split at the model's threshold.
    $("meter").style.setProperty("--thr", (m.threshold * 100) + "%");
    const needle = $("needle");
    needle.style.left = "0";
    setTimeout(() => {
      needle.style.left = "calc(" + Math.min(100, m.fake_probability * 100) + "% - 3px)";
    }, 40);

    // Model details
    const meta = $("modelmeta");
    meta.textContent = "";
    meta.append(span("Decision threshold " + m.threshold));
    if (m.media_type === "video") {
      meta.append(span("Frames scored " + m.frames_scored + " of " + m.frames_sampled));
      meta.append(span("Frames flagged fake " + pct(m.fake_frame_ratio, 0)));
    } else if (m.face_crop_used) {
      meta.append(span("Face detected and cropped"));
    }

    const inputs = $("inputs");
    inputs.textContent = "";
    const mi = figure(m.model_input, "Region analysed by the model");
    if (mi) inputs.append(mi);

    // Forensic signals
    const sigs = $("sigs");
    sigs.textContent = "";
    (fx.signals || []).forEach((s) => {
      const row = document.createElement("div");
      row.className = "sig";
      const name = document.createElement("strong");
      name.textContent = s.name;
      const body = document.createElement("div");
      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("div");
      fill.style.width = Math.round(s.value * 100) + "%";
      bar.append(fill);
      const txt = span(s.text);
      body.append(bar, txt);
      if (s.measure) {
        const sm = document.createElement("small");
        sm.textContent = s.measure;
        body.append(sm);
      }
      row.append(name, body);
      sigs.append(row);
    });

    // ELA heat map + noise visualisation
    const maps = $("maps");
    maps.textContent = "";
    (fx.maps || []).forEach((mp) => {
      const f = figure(mp.image, mp.label);
      if (f) maps.append(f);
    });

    // Video frame thumbnails, bordered by the model's per-frame score
    const frames = $("frames");
    frames.textContent = "";
    (fx.frames || []).forEach((fr) => {
      const p = fr.fake_probability;
      const cls = "frame" + (p === null || p === undefined ? "" :
        p >= m.threshold ? " hot" : p >= m.threshold * 0.7 ? " mid" : "");
      const cap = fr.label + (p === null || p === undefined ? " · no face" : " · " + pct(p, 0) + " fake");
      const f = figure(fr.image, cap, cls);
      if (f) frames.append(f);
    });

    result.style.display = "block";
  }

  function reset() {
    releasePreview();
    selectedFile = null;
    input.value = "";
    stage.innerHTML = "";
    stage.style.display = "none";
    stage.classList.remove("scanning");
    drop.style.display = "block";
    goBtn.disabled = true;
    goBtn.textContent = "Analyse";
    clearBtn.style.display = "none";
    result.style.display = "none";
    say("");
  }

  function pick(file) {
    if (!file) return;
    if (!ALLOWED_TYPES.includes(file.type)) { say("Only JPG, PNG or MP4 files, please.", true); return; }
    if (file.size > MAX_BYTES) { say("That file is over 50 MB.", true); return; }

    releasePreview();
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    say("");
    result.style.display = "none";

    let preview;
    if (file.type.startsWith("video/")) {
      preview = document.createElement("video");
      preview.controls = true;
      preview.muted = true;
    } else {
      preview = document.createElement("img");
      preview.alt = "Selected file";
    }
    preview.src = previewUrl;
    stage.innerHTML = "";
    stage.appendChild(preview);

    drop.style.display = "none";
    stage.style.display = "block";
    goBtn.disabled = false;
    clearBtn.style.display = "";
  }

  /* ---------- Events ---------- */

  goBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    goBtn.disabled = true;
    goBtn.textContent = "Analysing…";
    stage.classList.add("scanning");
    result.style.display = "none";
    say("");
    try {
      showResult(await analyzeFile(selectedFile));
    } catch (err) {
      say(err.message || "Could not analyse that file. Please try again.", true);
    } finally {
      stage.classList.remove("scanning");
      goBtn.textContent = "Analyse";
      goBtn.disabled = false;
    }
  });

  input.addEventListener("change", (e) => pick(e.target.files[0]));
  clearBtn.addEventListener("click", reset);

  ["dragover", "dragenter"].forEach((type) =>
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("on"); }));
  ["dragleave", "drop"].forEach((type) =>
    drop.addEventListener(type, (e) => {
      e.preventDefault();
      drop.classList.remove("on");
      if (type === "drop") pick(e.dataTransfer.files[0]);
    }));
})();
