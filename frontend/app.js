// Synvello browser client with generation/epoch-aware audio playback queue invalidation (v2.1 §3)

const els = {
  connStatus: document.getElementById("connStatus"),
  engineBadge: document.getElementById("engineBadge"),
  btnConnect: document.getElementById("btnConnect"),
  btnDisconnect: document.getElementById("btnDisconnect"),
  btnEmergencyStop: document.getElementById("btnEmergencyStop"),
  btnMic: document.getElementById("btnMic"),
  btnInterrupt: document.getElementById("btnInterrupt"),
  btnSend: document.getElementById("btnSend"),
  btnDelegateWrite: document.getElementById("btnDelegateWrite"),
  btnRefreshHealth: document.getElementById("btnRefreshHealth"),
  textInput: document.getElementById("textInput"),
  fixtureSelect: document.getElementById("fixtureSelect"),
  wavUpload: document.getElementById("wavUpload"),
  chkSpeech: document.getElementById("chkSpeech"),
  indListening: document.getElementById("indListening"),
  indSpeaking: document.getElementById("indSpeaking"),
  transcript: document.getElementById("transcript"),
  taskList: document.getElementById("taskList"),
  approvalBanner: document.getElementById("approvalBanner"),
  diagnosticsBox: document.getElementById("diagnosticsBox"),
  auditLog: document.getElementById("auditLog"),
};

let ws = null;
let sessionId = null;
let currentEpoch = 0;
let activeGenId = null;
let tasks = new Map();
let assistantBubbles = new Map();

// Revision-aware audio playback queue (v2.1 §3)
let audioQueue = [];
let currentAudio = null;
let isPlayingAudio = false;
let invalidatedGenerations = new Set();

// Mic capture state
let micStream = null;
let audioCtx = null;
let scriptNode = null;

function setConnectedUI(connected) {
  els.connStatus.textContent = connected ? `Connected (${sessionId || ""})` : "Disconnected";
  els.connStatus.className = `status-pill ${connected ? "connected" : "disconnected"}`;
  els.btnConnect.disabled = connected;
  els.btnDisconnect.disabled = !connected;
  els.btnMic.disabled = !connected;
  els.btnInterrupt.disabled = !connected;
  els.btnSend.disabled = !connected;
  els.btnDelegateWrite.disabled = !connected;
  els.textInput.disabled = !connected;
}

function flushPlaybackQueue(reason) {
  const dropped = audioQueue.length;
  audioQueue = [];
  if (currentAudio) {
    try {
      currentAudio.pause();
      currentAudio.src = "";
    } catch (_) {}
    currentAudio = null;
  }
  isPlayingAudio = false;
  els.indSpeaking.textContent = "Speaking: idle";
  els.indSpeaking.className = "ind";
  if (dropped > 0) {
    appendSystemMessage(`Playback queue flushed (${dropped} invalidated chunk(s) discarded: ${reason}).`);
  }
}

function enqueueAudioChunk(chunkMsg) {
  const genId = chunkMsg.generation_id;
  const epoch = chunkMsg.conversation_epoch;
  // Drop stale/invalidated chunks immediately
  if (epoch < currentEpoch || invalidatedGenerations.has(genId)) {
    return;
  }
  audioQueue.push(chunkMsg);
  if (!isPlayingAudio) {
    playNextAudio();
  }
}

function playNextAudio() {
  if (audioQueue.length === 0) {
    isPlayingAudio = false;
    els.indSpeaking.textContent = "Speaking: idle";
    els.indSpeaking.className = "ind";
    return;
  }
  const item = audioQueue.shift();
  if (item.conversation_epoch < currentEpoch || invalidatedGenerations.has(item.generation_id)) {
    playNextAudio();
    return;
  }
  isPlayingAudio = true;
  els.indSpeaking.textContent = `Speaking: gen #${item.generation_id}`;
  els.indSpeaking.className = "ind active";

  const bytes = Uint8Array.from(atob(item.payload.wav_b64), (c) => c.charCodeAt(0));
  const blob = new Blob([bytes], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  currentAudio = audio;
  audio.onended = () => {
    URL.revokeObjectURL(url);
    currentAudio = null;
    playNextAudio();
  };
  audio.onerror = () => {
    URL.revokeObjectURL(url);
    currentAudio = null;
    playNextAudio();
  };
  audio.play().catch(() => {
    URL.revokeObjectURL(url);
    currentAudio = null;
    playNextAudio();
  });
}

function appendMessage(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  div.appendChild(body);
  els.transcript.appendChild(div);
  els.transcript.scrollTop = els.transcript.scrollHeight;
  return body;
}

function appendSystemMessage(text) {
  appendMessage("system", text);
}

function renderTasks() {
  els.taskList.replaceChildren();
  if (tasks.size === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "No background tasks yet.";
    els.taskList.appendChild(empty);
    els.approvalBanner.classList.add("hidden");
    return;
  }
  let awaiting = null;
  for (const t of tasks.values()) {
    const mode = t.permissions ? t.permissions.mode : "read_only";
    if (t.state === "awaiting_approval" && mode !== "read_only") awaiting = t;
    const card = document.createElement("div");
    card.className = "task-card";

    const top = document.createElement("div");
    top.className = "task-top";
    const idStrong = document.createElement("strong");
    idStrong.textContent = String(t.task_id || "");
    const metaSpan = document.createElement("span");
    metaSpan.textContent = `rev ${t.revision} · ${t.state} · `;
    const modeCode = document.createElement("code");
    modeCode.textContent = String(mode);
    metaSpan.appendChild(modeCode);
    top.appendChild(idStrong);
    top.appendChild(metaSpan);
    card.appendChild(top);

    const goalDiv = document.createElement("div");
    goalDiv.textContent = String(t.goal || "");
    card.appendChild(goalDiv);

    const progDiv = document.createElement("div");
    progDiv.className = "muted";
    progDiv.textContent = String(t.progress || "");
    card.appendChild(progDiv);

    if (t.result_summary) {
      const resDiv = document.createElement("div");
      resDiv.style.marginTop = "4px";
      resDiv.style.color = "#86efac";
      resDiv.textContent = String(t.result_summary);
      card.appendChild(resDiv);
    }
    if (t.error) {
      const errDiv = document.createElement("div");
      errDiv.style.marginTop = "4px";
      errDiv.style.color = "#fca5a5";
      errDiv.textContent = `Error: ${t.error}`;
      card.appendChild(errDiv);
    }

    const actions = document.createElement("div");
    actions.className = "task-actions";
    if (!["completed", "cancelled", "failed"].includes(t.state)) {
      if (t.state === "awaiting_approval" && mode !== "read_only") {
        const btnApp = document.createElement("button");
        btnApp.className = "btn btn-sm btn-primary";
        btnApp.textContent = "Approve Write";
        btnApp.onclick = () =>
          sendWS({ type: "task.approve", task_id: t.task_id, expected_revision: t.revision });
        actions.appendChild(btnApp);
      }
      if (mode !== "read_only") {
        const btnRO = document.createElement("button");
        btnRO.className = "btn btn-sm btn-warn";
        btnRO.textContent = "Downgrade Read-Only";
        btnRO.onclick = () =>
          sendWS({
            type: "task.steer",
            task_id: t.task_id,
            instructions: "Don't modify anything. Read-only.",
            downgrade_read_only: true,
            restart: false,
          });
        actions.appendChild(btnRO);
      }
      const btnCancel = document.createElement("button");
      btnCancel.className = "btn btn-sm btn-danger";
      btnCancel.textContent = "Cancel";
      btnCancel.onclick = () => sendWS({ type: "task.cancel", task_id: t.task_id });
      actions.appendChild(btnCancel);
    }
    card.appendChild(actions);
    els.taskList.appendChild(card);
  }

  if (awaiting) {
    els.approvalBanner.classList.remove("hidden");
    els.approvalBanner.replaceChildren();
    els.approvalBanner.append("Permission approval required for ");
    const strong = document.createElement("strong");
    strong.textContent = String(awaiting.task_id || "");
    els.approvalBanner.append(strong, ` (${awaiting.goal || ""}).`);
  } else {
    els.approvalBanner.classList.add("hidden");
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function sendWS(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

async function refreshDiagnostics() {
  try {
    const hResp = await fetch("/api/health");
    const health = await hResp.json();
    els.diagnosticsBox.textContent = JSON.stringify(health, null, 2);
    if (health.capabilities && health.capabilities.engine_label) {
      els.engineBadge.textContent = health.capabilities.engine_label;
    }
    if (sessionId) {
      const aResp = await fetch(`/api/audit?session_id=${encodeURIComponent(sessionId)}&limit=15`);
      const audit = await aResp.json();
      if (audit.entries && audit.entries.length > 0) {
        els.auditLog.replaceChildren();
        for (const e of audit.entries) {
          const item = document.createElement("div");
          item.className = `audit-item ${e.allowed ? "" : "denied"}`;
          const act = document.createElement("strong");
          act.textContent = String(e.action || "");
          item.append(act, ` ${e.tool_name || ""} — ${e.reason || ""}`);
          els.auditLog.appendChild(item);
        }
      }
    }
  } catch (err) {
    els.diagnosticsBox.textContent = `Health fetch failed: ${err}`;
  }
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    setConnectedUI(true);
    refreshDiagnostics();
  };
  ws.onclose = () => {
    setConnectedUI(false);
    flushPlaybackQueue("disconnected");
    stopMic();
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    handleEvent(msg);
  };
}

function handleEvent(msg) {
  const t = msg.type;
  if (typeof msg.conversation_epoch === "number" && msg.conversation_epoch > currentEpoch) {
    currentEpoch = msg.conversation_epoch;
  }

  if (t === "session.ready") {
    sessionId = msg.session_id;
    currentEpoch = typeof msg.conversation_epoch === "number" ? msg.conversation_epoch : 0;
    activeGenId = null;
    invalidatedGenerations.clear();
    assistantBubbles.clear();
    tasks.clear();
    renderTasks();
    setConnectedUI(true);
    const fixtures = msg.payload.fixtures || [];
    els.fixtureSelect.replaceChildren();
    for (const f of fixtures) {
      const opt = document.createElement("option");
      opt.value = String(f.path || "");
      opt.textContent = String(f.name || "");
      els.fixtureSelect.appendChild(opt);
    }
    if (els.fixtureSelect.value) {
      sendWS({ type: "config.workspace", workspace_path: els.fixtureSelect.value });
    }
    appendSystemMessage(`Session ${sessionId} ready (${msg.payload.capabilities.engine_label}, agent=${msg.payload.agent_backend}).`);
  } else if (t === "user.transcript") {
    appendMessage("user", msg.payload.text, `epoch ${msg.conversation_epoch}`);
  } else if (t === "user.interrupt" || t === "assistant.generation_cancelled") {
    if (msg.generation_id != null) invalidatedGenerations.add(msg.generation_id);
    flushPlaybackQueue(msg.payload.reason || t);
  } else if (t === "assistant.generation_start") {
    activeGenId = msg.generation_id;
    const body = appendMessage("assistant", "", `Synvello · gen #${msg.generation_id}`);
    assistantBubbles.set(msg.generation_id, body);
  } else if (t === "assistant.text_delta") {
    if (invalidatedGenerations.has(msg.generation_id)) return;
    let body = assistantBubbles.get(msg.generation_id);
    if (!body) {
      body = appendMessage("assistant", "", `Synvello · gen #${msg.generation_id}`);
      assistantBubbles.set(msg.generation_id, body);
    }
    body.textContent += msg.payload.delta || "";
    els.transcript.scrollTop = els.transcript.scrollHeight;
  } else if (t === "assistant.audio_chunk") {
    enqueueAudioChunk(msg);
  } else if (t === "task.created" || t === "task.approval_required" || t === "task.steered" || t === "task.completed" || t === "task.failed") {
    if (msg.payload.task) {
      tasks.set(msg.payload.task.task_id, msg.payload.task);
      renderTasks();
    }
    refreshDiagnostics();
  } else if (t === "task.updated") {
    const existing = tasks.get(msg.task_id);
    if (existing) {
      existing.state = msg.payload.state;
      existing.progress = msg.payload.progress;
      renderTasks();
    }
  } else if (t === "task.cancelled") {
    const existing = tasks.get(msg.task_id);
    if (existing) {
      existing.state = "cancelled";
      existing.progress = msg.payload.reason || "Cancelled";
      renderTasks();
    }
    appendSystemMessage(`Task ${msg.task_id} cancelled (${msg.payload.cancel_ack_ms} ms ack).`);
  } else if (t === "task.result_delivered") {
    appendMessage("assistant", msg.payload.summary, `Task ${msg.task_id} rev ${msg.task_revision} result`);
  } else if (t === "permission.changed" || t === "permission.denied") {
    appendSystemMessage(`${t}: ${msg.payload.mode || msg.payload.reason || ""}`);
    refreshDiagnostics();
  } else if (t === "runtime.emergency_stop") {
    flushPlaybackQueue("emergency_stop");
    appendSystemMessage("EMERGENCY STOP executed: generation halted and all active tasks cancelled.");
    refreshDiagnostics();
  } else if (t === "runtime.error") {
    appendSystemMessage(`Error (${msg.payload.source}): ${msg.payload.error}`);
  }
}

async function startMic() {
  if (micStream) {
    stopMic();
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const src = audioCtx.createMediaStreamSource(micStream);
    if (audioCtx.audioWorklet) {
      await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
      scriptNode = new AudioWorkletNode(audioCtx, "pcm-20ms-processor");
      scriptNode.port.onmessage = (ev) => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(ev.data);
        }
      };
      src.connect(scriptNode);
    } else {
      scriptNode = audioCtx.createScriptProcessor(1024, 1, 1);
      scriptNode.onaudioprocess = (e) => {
        const float32 = e.inputBuffer.getChannelData(0);
        const int16 = new Int16Array(float32.length);
        for (let i = 0; i < float32.length; i++) {
          int16[i] = Math.max(-32768, Math.min(32767, Math.floor(float32[i] * 32767)));
        }
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(int16.buffer);
        }
      };
      src.connect(scriptNode);
      scriptNode.connect(audioCtx.destination);
    }
    els.btnMic.textContent = "Stop Mic";
    els.indListening.textContent = "Listening: live mic (20ms)";
    els.indListening.className = "ind active";
  } catch (err) {
    appendSystemMessage(`Microphone unavailable (${err.message}); use WAV upload or text input.`);
  }
}

function stopMic() {
  if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  els.btnMic.textContent = "Start Mic";
  els.indListening.textContent = "Listening: off";
  els.indListening.className = "ind";
}

els.btnConnect.onclick = connect;
els.btnDisconnect.onclick = () => ws && ws.close();
els.btnMic.onclick = startMic;
els.btnInterrupt.onclick = () => {
  flushPlaybackQueue("user_interrupt_button");
  sendWS({ type: "user.interrupt" });
};
els.btnEmergencyStop.onclick = () => {
  flushPlaybackQueue("emergency_stop");
  sendWS({ type: "runtime.emergency_stop" });
};
els.btnRefreshHealth.onclick = refreshDiagnostics;
els.chkSpeech.onchange = () => sendWS({ type: "config.speech", enabled: els.chkSpeech.checked });
els.fixtureSelect.onchange = () =>
  sendWS({ type: "config.workspace", workspace_path: els.fixtureSelect.value });

els.btnSend.onclick = () => {
  const text = els.textInput.value.trim();
  if (!text) return;
  els.textInput.value = "";
  sendWS({ type: "user.text", text, workspace_path: els.fixtureSelect.value });
};
els.textInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") els.btnSend.click();
});

els.btnDelegateWrite.onclick = () => {
  sendWS({
    type: "task.delegate",
    goal: "Inspect startup failure and prepare fix (requires write approval)",
    workspace_path: els.fixtureSelect.value,
    mode: "read_write",
    allow_write_file: true,
  });
};

els.wavUpload.onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  sendWS({ type: "user.audio_wav", wav_b64: btoa(bin), workspace_path: els.fixtureSelect.value });
  els.wavUpload.value = "";
};

// Auto-connect on load
connect();
