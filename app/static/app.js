// Telugu Voice Studio — Client Application Logic

const state = {
  models: [],
  prompts: [],
  promptIdx: 0,
  mediaRecorder: null,
  audioChunks: [],
  pendingBlob: null,
  recStartMs: 0,
  recTimerHandle: null,
  audioCtx: null,
  analyser: null,
  meterAnim: null,
  activeStream: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, type = "info") {
  const el = $("toast");
  el.textContent = msg;
  el.className = `toast ${type}`;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3600);
}

// ---------- Tabs ----------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
  });
});

// ---------- Status & Models ----------
async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const rt = data.runtime;
    if (!rt.torch_installed || !rt.transformers_installed) {
      $("devicePill").textContent = "⚠ PyTorch/Transformers missing";
    } else if (rt.cuda_available) {
      $("devicePill").textContent = `⚡ GPU: ${rt.gpu_name}`;
    } else {
      $("devicePill").textContent = "💻 Running on CPU (fast)";
    }
    $("datasetPill").textContent = `${data.dataset.clip_count} clips · ${data.dataset.total_duration_min} min`;
    $("modelsPill").textContent = `${data.custom_model_count} custom voice${data.custom_model_count === 1 ? "" : "s"}`;
  } catch (err) {
    console.error("Status error:", err);
  }
}

async function loadModels(selectId = null) {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.models = data.models || [];
    state.defaultModelId = data.default_model_id || "base:facebook/mms-tts-tel";

    const select = $("modelSelect");
    const prevValue = selectId || select.value;
    select.innerHTML = "";

    const clonedVoices = state.models.filter((m) => m.type === "clone");
    const customModels = state.models.filter((m) => m.type === "custom");
    const baseModels = state.models.filter((m) => m.type !== "custom" && m.type !== "clone");

    if (clonedVoices.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "✨ Expressive Cloned Voices (IndicF5)";
      clonedVoices.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        const defTag = m.id === state.defaultModelId ? " ★ Default" : "";
        opt.textContent = `${m.name} (${m.language_label})${defTag}`;
        grp.appendChild(opt);
      });
      select.appendChild(grp);
    }

    if (customModels.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "★ Fine-Tuned Custom Voices (VITS)";
      customModels.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        const defTag = m.id === state.defaultModelId ? " ★ Default" : "";
        opt.textContent = `${m.name} (${m.language_label})${defTag}`;
        grp.appendChild(opt);
      });
      select.appendChild(grp);
    }

    const baseGrp = document.createElement("optgroup");
    baseGrp.label = "Built-in Free Base Voices (Meta MMS)";
    baseModels.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name;
      baseGrp.appendChild(opt);
    });
    select.appendChild(baseGrp);

    if (prevValue && state.models.some((m) => m.id === prevValue)) {
      select.value = prevValue;
    } else if (state.defaultModelId && state.models.some((m) => m.id === state.defaultModelId)) {
      select.value = state.defaultModelId;
    } else if (clonedVoices.length > 0) {
      select.value = clonedVoices[0].id;
    } else if (customModels.length > 0) {
      select.value = customModels[0].id;
    } else {
      select.value = "base:facebook/mms-tts-tel";
    }
    updateModelDesc();
    renderClonedVoicesList(clonedVoices);
    renderCustomModelsList(customModels);
  } catch (err) {
    showToast("Failed to load models", "error");
  }
}

function updateModelDesc() {
  const id = $("modelSelect").value;
  const found = state.models.find((m) => m.id === id);
  $("modelDesc").textContent = found ? found.description : "";
}

function renderClonedVoicesList(clonedVoices) {
  const wrap = $("clonedVoicesList");
  if (!wrap) return;
  if (!clonedVoices.length) {
    wrap.innerHTML =
      '<p class="empty">No cloned voices yet. Upload an audio recording (10s – 10 min) on the left and click Clone Voice!</p>';
    return;
  }
  wrap.innerHTML = "";
  clonedVoices.forEach((m) => {
    const isDef = m.id === state.defaultModelId;
    const styleBadges = (m.styles || [])
      .map((s) => `<span class="badge" style="font-size:11px;margin-right:4px;">${escapeHtml(s)}</span>`)
      .join("");
    const durLabel = m.source_duration_sec ? `${(m.source_duration_sec / 60).toFixed(1)} min source` : "";
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML = `
      <div class="list-item-top">
        <div>
          <div class="list-item-title">${escapeHtml(m.name)} ${isDef ? '<span class="badge">★ Default</span>' : ""}</div>
          <div class="list-item-meta">${escapeHtml(m.language_label)} · ${escapeHtml(durLabel)}</div>
        </div>
      </div>
      <div style="margin:6px 0 8px;">${styleBadges}</div>
      <div class="inline-actions">
        ${isDef ? "" : `<button class="btn secondary sm def-clone-btn" data-id="${escapeHtml(m.id)}">Set Default</button>`}
        <button class="btn primary sm use-clone-btn" data-id="${escapeHtml(m.id)}">Use Voice</button>
        <button class="btn ghost sm del-clone-btn" data-slug="${escapeHtml(m.slug)}">Delete</button>
      </div>
    `;
    wrap.appendChild(div);
  });

  wrap.querySelectorAll(".def-clone-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await fetch("/api/models/default", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: btn.dataset.id }),
      });
      if (res.ok) {
        showToast("Default voice updated!", "success");
        await loadModels(btn.dataset.id);
      }
    });
  });

  wrap.querySelectorAll(".use-clone-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("modelSelect").value = btn.dataset.id;
      updateModelDesc();
      document.querySelector('.tab[data-tab="generate"]').click();
      showToast("Cloned voice selected!", "success");
    });
  });

  wrap.querySelectorAll(".del-clone-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const slug = btn.dataset.slug;
      if (!confirm(`Delete cloned voice "${slug}"?`)) return;
      const res = await fetch(`/api/clone/${encodeURIComponent(slug)}`, { method: "DELETE" });
      if (res.ok) {
        showToast("Cloned voice deleted");
        await loadModels();
        await refreshStatus();
      }
    });
  });
}

function renderCustomModelsList(customModels) {
  const wrap = $("customModelsList");
  if (!customModels.length) {
    wrap.innerHTML =
      '<p class="empty">No custom voice models imported yet. Record your dataset, run the free Colab trainer, and import your model ZIP above!</p>';
    return;
  }
  wrap.innerHTML = "";
  customModels.forEach((m) => {
    const isDef = m.id === state.defaultModelId;
    const row = document.createElement("div");
    row.className = "model-row";
    row.innerHTML = `
      <div>
        <strong>${escapeHtml(m.name)}</strong> ${isDef ? '<span class="badge">★ Default Voice</span>' : ""}
        <div class="list-item-meta">${escapeHtml(m.language_label)} · Imported ${escapeHtml(m.created_at || "")}</div>
      </div>
      <div class="inline-actions">
        ${isDef ? "" : `<button class="btn secondary sm def-model-btn" data-id="${escapeHtml(m.id)}">Set Default</button>`}
        <button class="btn primary sm use-model-btn" data-id="${escapeHtml(m.id)}">Use Voice</button>
        <button class="btn ghost sm del-model-btn" data-slug="${escapeHtml(m.slug)}">Delete</button>
      </div>
    `;
    wrap.appendChild(row);
  });

  wrap.querySelectorAll(".def-model-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await fetch("/api/models/default", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: btn.dataset.id }),
      });
      if (res.ok) {
        showToast("Default voice updated!", "success");
        await loadModels(btn.dataset.id);
      }
    });
  });

  wrap.querySelectorAll(".use-model-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("modelSelect").value = btn.dataset.id;
      updateModelDesc();
      document.querySelector('.tab[data-tab="generate"]').click();
      showToast("Custom voice selected!", "success");
    });
  });

  wrap.querySelectorAll(".del-model-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const slug = btn.dataset.slug;
      if (!confirm(`Delete custom voice "${slug}"?`)) return;
      const res = await fetch(`/api/models/${encodeURIComponent(slug)}`, { method: "DELETE" });
      if (res.ok) {
        showToast("Custom model deleted", "success");
        await loadModels();
        await refreshStatus();
      }
    });
  });
}

$("modelSelect").addEventListener("change", updateModelDesc);
$("refreshModelsBtn").addEventListener("click", () => loadModels());
if ($("refreshClonesBtn")) {
  $("refreshClonesBtn").addEventListener("click", () => loadModels());
}

if ($("cloneVoiceForm")) {
  $("cloneVoiceForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("cloneAudioInput").files[0];
    const name = $("cloneNameInput").value.trim();
    const lang = $("cloneLangSelect").value;
    if (!file || !name) return;

    $("cloneVoiceBtn").disabled = true;
    $("cloneStatus").textContent = "Analyzing audio, extracting expressive styles & transcribing anchors (~30–60s)...";

    try {
      const fd = new FormData();
      fd.append("audio", file, file.name);
      fd.append("name", name);
      fd.append("language", lang);
      fd.append("set_default", $("cloneSetDefaultCheck").checked ? "true" : "false");
      const manualTxt = $("cloneRefTextInput").value.trim();
      if (manualTxt) fd.append("ref_text", manualTxt);

      const res = await fetch("/api/clone/create", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Voice cloning failed");

      $("cloneNameInput").value = "";
      $("cloneAudioInput").value = "";
      $("cloneRefTextInput").value = "";
      const styleCount = Object.keys(data.profile.styles || {}).length;
      $("cloneStatus").textContent = `Cloned "${name}" with ${styleCount} expressive style(s)! Ready to generate speech.`;
      showToast(`Voice "${name}" cloned and ready!`, "success");
      await loadModels(data.model_id);
      await refreshStatus();
    } catch (err) {
      $("cloneStatus").textContent = "";
      showToast(err.message, "error");
    } finally {
      $("cloneVoiceBtn").disabled = false;
    }
  });
}

// ---------- Tab 1: Generate Speech ----------
$("ttsText").addEventListener("input", () => {
  $("charCounter").textContent = `${$("ttsText").value.length} chars`;
});

$("speedRange").addEventListener("input", () => {
  $("speedVal").textContent = `${parseFloat($("speedRange").value).toFixed(2)}×`;
});

$("expressiveRange").addEventListener("input", () => {
  $("expressiveVal").textContent = parseFloat($("expressiveRange").value).toFixed(2);
});

$("pauseRange").addEventListener("input", () => {
  $("pauseVal").textContent = `${$("pauseRange").value} ms`;
});

$("sampleTeluguBtn").addEventListener("click", () => {
  $("ttsText").value =
    "నమస్కారం! ఇది నా స్వంత తెలుగు వాయిస్ స్టూడియో. మీరు ఏ తెలుగు టెక్స్ట్‌నైనా ఇక్కడ పేస్ట్ చేస్తే, అది వెంటనే స్పష్టమైన ఆడియో ఫైల్‌గా మారుతుంది.";
  $("charCounter").textContent = `${$("ttsText").value.length} chars`;
});

$("clearTextBtn").addEventListener("click", () => {
  $("ttsText").value = "";
  $("charCounter").textContent = "0 chars";
});

$("generateBtn").addEventListener("click", async () => {
  const text = $("ttsText").value.trim();
  if (!text) {
    showToast("Please paste or type some text first.", "error");
    return;
  }

  const btn = $("generateBtn");
  btn.disabled = true;
  $("genStatus").textContent = "Generating audio... (first run downloads the base model once)";

  try {
    const res = await fetch("/api/tts/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        model_id: $("modelSelect").value,
        output_format: $("formatSelect").value,
        speaking_rate: parseFloat($("speedRange").value),
        noise_scale: parseFloat($("expressiveRange").value),
        sentence_pause_ms: parseInt($("pauseRange").value, 10),
        expression_mode: $("expressionSelect") ? $("expressionSelect").value : "auto",
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Generation failed");
    }

    let playbackUrl = `${data.audio_url}?t=${Date.now()}`;
    let downloadHref = data.download_url;
    if (data.audio_base64) {
      const bin = atob(data.audio_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: data.mime_type || "audio/mpeg" });
      if (state.lastBlobUrl) URL.revokeObjectURL(state.lastBlobUrl);
      state.lastBlobUrl = URL.createObjectURL(blob);
      playbackUrl = state.lastBlobUrl;
      downloadHref = state.lastBlobUrl;
    }

    const expTag =
      data.expressions_used && data.expressions_used.length
        ? ` · Expression: ${data.expressions_used.join(", ")}`
        : "";
    $("resultFilename").textContent = data.filename;
    $("resultMeta").textContent = `${data.duration_sec}s · ${data.format.toUpperCase()} · Generated in ${data.generation_sec}s (${data.device_used.toUpperCase()})${expTag}`;
    $("resultDownload").href = downloadHref;
    $("resultDownload").download = data.filename;
    $("resultAudio").src = playbackUrl;
    $("resultBox").classList.remove("hidden");
    $("resultAudio").play().catch(() => {});
    $("genStatus").textContent = `Done in ${data.generation_sec}s`;
    showToast("Audio generated!", "success");
    await loadOutputs();
  } catch (err) {
    $("genStatus").textContent = "";
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
});

async function loadOutputs() {
  try {
    const res = await fetch("/api/outputs");
    const data = await res.json();
    const list = $("outputsList");
    const items = data.outputs || [];

    if (!items.length) {
      list.innerHTML = '<p class="empty">No audio files generated yet.</p>';
      return;
    }

    list.innerHTML = "";
    items.forEach((item) => {
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `
        <div class="list-item-top">
          <div>
            <div class="list-item-title">${escapeHtml(item.filename)}</div>
            <div class="list-item-meta">${item.format.toUpperCase()} · ${item.size_kb} KB · ${escapeHtml(item.created_at)}</div>
          </div>
          <div class="inline-actions">
            <a class="btn primary sm" href="${escapeHtml(item.download_url)}" download>⬇</a>
            <button class="btn ghost sm del-out-btn" data-name="${escapeHtml(item.filename)}">✕</button>
          </div>
        </div>
        <audio controls preload="none" src="${escapeHtml(item.audio_url)}"></audio>
      `;
      list.appendChild(div);
    });

    list.querySelectorAll(".del-out-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await fetch(`/api/outputs/${encodeURIComponent(btn.dataset.name)}`, { method: "DELETE" });
        if (res.ok) loadOutputs();
      });
    });
  } catch (err) {
    console.error("Outputs load error:", err);
  }
}

$("refreshOutputsBtn").addEventListener("click", loadOutputs);

// ---------- Tab 2: Record Dataset ----------
async function loadPrompts() {
  const lang = $("promptLangSelect").value;
  const res = await fetch(`/api/prompts?language=${encodeURIComponent(lang)}`);
  const data = await res.json();
  state.prompts = data.prompts || [];
  if (state.promptIdx >= state.prompts.length) {
    state.promptIdx = 0;
  }
  renderCurrentPrompt();
}

function renderCurrentPrompt() {
  if (!state.prompts.length) return;
  const p = state.prompts[state.promptIdx];
  $("promptCounter").textContent = `Prompt ${state.promptIdx + 1} / ${state.prompts.length}`;
  $("promptTextEdit").value = p.text;
  $("promptRecordedBadge").classList.toggle("hidden", !p.recorded);
}

$("promptLangSelect").addEventListener("change", () => {
  state.promptIdx = 0;
  loadPrompts();
});

$("prevPromptBtn").addEventListener("click", () => {
  if (!state.prompts.length) return;
  state.promptIdx = (state.promptIdx - 1 + state.prompts.length) % state.prompts.length;
  renderCurrentPrompt();
});

$("nextPromptBtn").addEventListener("click", () => {
  if (!state.prompts.length) return;
  state.promptIdx = (state.promptIdx + 1) % state.prompts.length;
  renderCurrentPrompt();
});

$("nextUnrecordedBtn").addEventListener("click", () => {
  const next = state.prompts.findIndex((p, i) => i > state.promptIdx && !p.recorded);
  const fallback = state.prompts.findIndex((p) => !p.recorded);
  if (next !== -1) {
    state.promptIdx = next;
  } else if (fallback !== -1) {
    state.promptIdx = fallback;
  } else {
    showToast("All prompts recorded! Add more custom prompts below.", "success");
  }
  renderCurrentPrompt();
});

function drawLevelMeter() {
  const canvas = $("levelCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!state.analyser) return;
  const data = new Uint8Array(state.analyser.fftSize);
  state.analyser.getByteTimeDomainData(data);

  let sumSq = 0;
  for (let i = 0; i < data.length; i++) {
    const v = (data[i] - 128) / 128;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / data.length);
  const level = Math.min(1, rms * 3.5);

  const barW = Math.round(w * level);
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, "#22c55e");
  grad.addColorStop(0.75, "#f59e0b");
  grad.addColorStop(1, "#ef4444");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, barW, h);

  // Waveform overlay
  ctx.strokeStyle = "rgba(255,255,255,0.6)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const slice = w / data.length;
  for (let i = 0; i < data.length; i += 4) {
    const y = (data[i] / 255) * h;
    if (i === 0) ctx.moveTo(0, y);
    else ctx.lineTo(i * slice, y);
  }
  ctx.stroke();

  state.meterAnim = requestAnimationFrame(drawLevelMeter);
}

function stopAudioMeter() {
  if (state.meterAnim) cancelAnimationFrame(state.meterAnim);
  state.meterAnim = null;
  if (state.audioCtx) {
    state.audioCtx.close().catch(() => {});
    state.audioCtx = null;
    state.analyser = null;
  }
  if (state.activeStream) {
    state.activeStream.getTracks().forEach((t) => t.stop());
    state.activeStream = null;
  }
  const ctx = $("levelCanvas").getContext("2d");
  ctx.clearRect(0, 0, $("levelCanvas").width, $("levelCanvas").height);
}

$("recordBtn").addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: false,
      },
    });
    state.activeStream = stream;
    state.audioChunks = [];
    state.pendingBlob = null;
    $("previewTake").classList.add("hidden");

    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : MediaRecorder.isTypeSupported("audio/webm")
      ? "audio/webm"
      : "";

    const mr = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    state.mediaRecorder = mr;

    mr.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
    };

    mr.onstop = () => {
      clearInterval(state.recTimerHandle);
      stopAudioMeter();
      const blob = new Blob(state.audioChunks, { type: mr.mimeType || "audio/webm" });
      state.pendingBlob = blob;
      $("takeAudio").src = URL.createObjectURL(blob);
      $("previewTake").classList.remove("hidden");
      $("recordBtn").classList.remove("hidden");
      $("stopBtn").classList.add("hidden");
      $("recorderStatus").textContent = "Listen back to your take, then click Save Clip & Next.";
    };

    // Start live meter
    state.audioCtx = new AudioContext();
    const src = state.audioCtx.createMediaStreamSource(stream);
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 1024;
    src.connect(state.analyser);
    drawLevelMeter();

    mr.start();
    state.recStartMs = Date.now();
    $("recTimer").textContent = "00:00";
    state.recTimerHandle = setInterval(() => {
      const sec = Math.floor((Date.now() - state.recStartMs) / 1000);
      const m = String(Math.floor(sec / 60)).padStart(2, "0");
      const s = String(sec % 60).padStart(2, "0");
      $("recTimer").textContent = `${m}:${s}`;
    }, 200);

    $("recordBtn").classList.add("hidden");
    $("stopBtn").classList.remove("hidden");
    $("recorderStatus").textContent = "Recording... Speak naturally and clearly, then click Stop.";
  } catch (err) {
    showToast("Microphone access denied or unavailable: " + err.message, "error");
  }
});

$("stopBtn").addEventListener("click", () => {
  if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
    state.mediaRecorder.stop();
  }
});

$("discardTakeBtn").addEventListener("click", () => {
  state.pendingBlob = null;
  $("previewTake").classList.add("hidden");
  $("recTimer").textContent = "00:00";
  $("recorderStatus").textContent = "Take discarded. Ready to record again.";
});

$("saveClipBtn").addEventListener("click", async () => {
  if (!state.pendingBlob) return;
  const text = $("promptTextEdit").value.trim();
  if (!text) {
    showToast("Transcript text cannot be empty.", "error");
    return;
  }

  $("saveClipBtn").disabled = true;
  try {
    const fd = new FormData();
    fd.append("audio", state.pendingBlob, "recording.webm");
    fd.append("text", text);
    fd.append("trim_silence", $("trimSilenceCheck").checked ? "true" : "false");
    fd.append("prompt_index", String(state.promptIdx));

    const res = await fetch("/api/dataset/record", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to save clip");

    state.pendingBlob = null;
    $("previewTake").classList.add("hidden");
    $("recTimer").textContent = "00:00";
    $("recorderStatus").textContent = `Saved ${data.clip.filename} (${data.clip.duration_sec}s, ${data.clip.peak_db} dB)`;
    showToast(`Saved ${data.clip.filename}!`, "success");

    await loadDataset();
    await loadPrompts();
    await refreshStatus();

    // Advance to next prompt automatically
    if (state.promptIdx + 1 < state.prompts.length) {
      state.promptIdx += 1;
      renderCurrentPrompt();
    }
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    $("saveClipBtn").disabled = false;
  }
});

$("uploadClipBtn").addEventListener("click", async () => {
  const file = $("uploadClipFile").files[0];
  const text = $("uploadClipText").value.trim();
  if (!file || !text) {
    showToast("Select an audio file and enter its exact transcript.", "error");
    return;
  }
  const fd = new FormData();
  fd.append("audio", file, file.name);
  fd.append("text", text);
  fd.append("trim_silence", $("trimSilenceCheck").checked ? "true" : "false");

  $("uploadClipBtn").disabled = true;
  try {
    const res = await fetch("/api/dataset/record", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    $("uploadClipFile").value = "";
    $("uploadClipText").value = "";
    showToast(`Added ${data.clip.filename} (${data.clip.duration_sec}s)`, "success");
    await loadDataset();
    await refreshStatus();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    $("uploadClipBtn").disabled = false;
  }
});

$("addPromptsBtn").addEventListener("click", async () => {
  const raw = $("customPromptsInput").value.trim();
  if (!raw) return;
  const res = await fetch("/api/prompts/custom", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ raw_text: raw }),
  });
  const data = await res.json();
  if (res.ok) {
    $("customPromptsInput").value = "";
    showToast(`Added ${data.added_count} new prompts!`, "success");
    await loadPrompts();
  }
});

async function loadDataset() {
  try {
    const res = await fetch("/api/dataset");
    const ds = await res.json();

    $("dsDuration").textContent = `${ds.total_duration_min} min`;
    $("dsClipCount").textContent = `${ds.clip_count} clip${ds.clip_count === 1 ? "" : "s"}`;
    $("dsProgressFill").style.width = `${ds.progress_pct}%`;
    $("readinessLabel").textContent = ds.readiness_label;
    $("trainDatasetStats").textContent = `${ds.clip_count} clips · ${ds.total_duration_min} minutes recorded (${ds.progress_pct}% of 10-min target)`;

    const list = $("clipsList");
    if (!ds.clips.length) {
      list.innerHTML = '<p class="empty">No recordings yet. Click Start Recording to capture your first clip!</p>';
      return;
    }

    list.innerHTML = "";
    ds.clips.forEach((c) => {
      const warningsHtml = (c.warnings || [])
        .map((w) => `<span class="warn-tag">⚠ ${escapeHtml(w)}</span>`)
        .join("");

      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `
        <div class="list-item-top">
          <div>
            <span class="list-item-title">${escapeHtml(c.filename)}</span>
            <span class="list-item-meta"> · ${c.duration_sec}s · ${c.peak_db} dB</span>
          </div>
          <button class="btn ghost sm del-clip-btn" data-id="${escapeHtml(c.id)}">✕</button>
        </div>
        ${warningsHtml}
        <div class="clip-text">${escapeHtml(c.text)}</div>
        <audio controls preload="none" src="${escapeHtml(c.audio_url)}"></audio>
      `;
      list.appendChild(div);
    });

    list.querySelectorAll(".del-clip-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await fetch(`/api/dataset/clip/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
        if (res.ok) {
          showToast("Clip removed");
          await loadDataset();
          await loadPrompts();
          await refreshStatus();
        }
      });
    });
  } catch (err) {
    console.error("Dataset load error:", err);
  }
}

// ---------- Tab 3: Import Trained Model ----------
$("importModelForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("modelZipInput").files[0];
  const name = $("voiceNameInput").value.trim();
  const lang = $("voiceLangSelect").value;
  if (!file || !name) return;

  $("importModelBtn").disabled = true;
  $("importStatus").textContent = "Importing model ZIP...";

  try {
    const fd = new FormData();
    fd.append("model_zip", file, file.name);
    fd.append("name", name);
    fd.append("language", lang);

    const res = await fetch("/api/models/import", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Import failed");

    $("voiceNameInput").value = "";
    $("modelZipInput").value = "";
    $("importStatus").textContent = `Imported "${name}"! Ready to generate speech.`;
    showToast(`Voice "${name}" imported!`, "success");
    await loadModels(data.model_id);
    await refreshStatus();
  } catch (err) {
    $("importStatus").textContent = "";
    showToast(err.message, "error");
  } finally {
    $("importModelBtn").disabled = false;
  }
});

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---------- Init ----------
(async function init() {
  await Promise.all([refreshStatus(), loadModels(), loadOutputs(), loadDataset(), loadPrompts()]);
})();
