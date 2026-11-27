(() => {
  const langSelect = document.getElementById("lang-select");
  const ttsToggle = document.getElementById("tts-toggle");
  const ttsIcon = document.getElementById("tts-icon");
  const ttsLabel = document.getElementById("tts-label");
  const resetBtn = document.getElementById("reset-btn");
  const chatLog = document.getElementById("chat-log");
  const micBtn = document.getElementById("mic-btn");
  const micIcon = document.getElementById("mic-icon");
  const micLabel = document.getElementById("mic-label");
  const eqBars = document.getElementById("eq-bars");
  const statusDot = document.getElementById("status-dot");
  const voiceStatus = document.getElementById("voice-status");
  const textForm = document.getElementById("text-form");
  const textInput = document.getElementById("text-input");
  const stageBadge = document.getElementById("stage-badge");
  const nsqfBadge = document.getElementById("nsqf-badge");
  const skillsList = document.getElementById("skills-list");

  const recommendationsSection = document.getElementById("recommendations-section");
  const recSwitcher = document.getElementById("rec-switcher");

  let sessionId = null;
  let ttsEnabled = true;
  let lastSpokenText = "";
  let currentAudio = null;
  let currentAudioUrl = null;
  let mediaRecorder = null;
  let recordedChunks = [];
  let latestSessionData = null;
  let selectedRecIdx = 0;

  // Load voices for fallback browser TTS
  let availableVoices = [];
  if ("speechSynthesis" in window) {
    const loadVoices = () => {
      availableVoices = window.speechSynthesis.getVoices() || [];
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
  }

  function pickVoiceForLang(lang) {
    if (!availableVoices.length) return null;
    const target = (lang || "hi-IN").toLowerCase();
    const prefix = target.split("-")[0];
    return (
      availableVoices.find((v) => v.lang.toLowerCase() === target) ||
      availableVoices.find((v) => v.lang.toLowerCase().startsWith(prefix)) ||
      null
    );
  }

  function stopSpeaking() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = null;
    }
    if ("speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch { /* ignore */ }
    }
  }

  async function speakText(text, lang) {
    if (!ttsEnabled || !text) return;
    if (text === lastSpokenText) return;
    lastSpokenText = text;
    stopSpeaking();

    const targetLang = lang || langSelect.value;
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang: targetLang }),
      });
      if (res.ok && res.status === 200) {
        const blob = await res.blob();
        if (blob.size > 0 && ttsEnabled) {
          currentAudioUrl = URL.createObjectURL(blob);
          currentAudio = new Audio(currentAudioUrl);
          currentAudio.onended = () => {
            if (currentAudioUrl) {
              URL.revokeObjectURL(currentAudioUrl);
              currentAudioUrl = null;
            }
          };
          await currentAudio.play();
          return;
        }
      }
    } catch {
      // Fallback to browser speechSynthesis below
    }

    if (!("speechSynthesis" in window)) return;
    try {
      const clean = text.replace(/\*\*/g, "").replace(/https?:\/\/\S+/g, "");
      const utter = new SpeechSynthesisUtterance(clean);
      utter.lang = targetLang;
      const voice = pickVoiceForLang(targetLang);
      if (voice) utter.voice = voice;
      utter.rate = 0.96;
      window.speechSynthesis.speak(utter);
    } catch {
      // Ignore TTS errors in restricted browsers
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatRichText(str) {
    let html = escapeHtml(str).replace(/\*\*(.+?)\*\*/g, '<strong class="text-primary font-semibold">$1</strong>');
    html = html.replace(
      /(https?:\/\/[^\s<]+)/g,
      '<a href="$1" target="_blank" rel="noopener noreferrer" class="text-tertiary underline font-semibold break-all">$1</a>'
    );
    return html.replace(/\n/g, "<br>");
  }

  function setStatus(msg, active = false) {
    voiceStatus.textContent = msg;
    if (active) {
      eqBars.classList.add("eq-active");
      eqBars.classList.remove("opacity-40");
      statusDot.classList.add("animate-ping");
    } else {
      eqBars.classList.remove("eq-active");
      eqBars.classList.add("opacity-40");
      statusDot.classList.remove("animate-ping");
    }
  }

  function showDetails(idx = 0) {
    if (!latestSessionData || !latestSessionData.recommendations || !latestSessionData.recommendations.length) {
      recommendationsSection.classList.add("hidden");
      return;
    }
    selectedRecIdx = Math.max(0, Math.min(idx, latestSessionData.recommendations.length - 1));
    renderDetailsPage(latestSessionData, selectedRecIdx);
    recommendationsSection.classList.remove("hidden");
  }

  function parseApplySteps(stepsText) {
    const cleaned = String(stepsText || "").trim();
    if (!cleaned) return [];
    const parts = cleaned.split(/\s*(?=\d+\.\s)/).filter(Boolean);
    return parts.map((p) => p.replace(/^\d+\.\s*/, "").trim());
  }

  function renderDetailsPage(data, idx) {
    const recs = data.recommendations || [];
    const r = recs[idx];
    if (!r) return;

    const topSkill = (data.mapped_skills && data.mapped_skills[0]) || null;
    const expText =
      data.profile && data.profile.experience_years !== null && data.profile.experience_years !== undefined
        ? `${data.profile.experience_years} yrs exp`
        : "Profile Ready";
    document.getElementById("detail-worker-pill").textContent = topSkill
      ? `${topSkill.code} • ${topSkill.name} (${expText})`
      : expText;

    // Switcher pills for all matched programs
    recSwitcher.innerHTML = recs
      .map(
        (item, i) => `
        <button
          type="button"
          data-rec-idx="${i}"
          class="px-3.5 py-2 rounded-lg text-xs font-bold transition-colors border ${
            i === idx
              ? "bg-primary text-on-primary border-primary"
              : "bg-surface-container-high text-on-surface-variant hover:text-on-surface border-outline-variant/30"
          }"
        >
          #${i + 1} ${escapeHtml(item.short_name)} (${item.match_pct}%)
        </button>`
      )
      .join("");

    recSwitcher.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        showDetails(Number(btn.getAttribute("data-rec-idx")));
      });
    });

    document.getElementById("detail-match-badge").textContent = `${r.match_pct}% Match`;
    document.getElementById("detail-type").textContent = r.program_type || "Government Skilling Scheme";
    document.getElementById("detail-title").textContent = r.name;
    document.getElementById("detail-ministry").textContent = r.ministry_or_scheme;
    document.getElementById("detail-summary").textContent = r.summary;

    const isEligible = r.eligibility_status === "Eligible";
    const eligStatusEl = document.getElementById("detail-elig-status");
    const eligIconBox = document.getElementById("detail-elig-icon-box");
    eligStatusEl.textContent = isEligible ? "Eligible ✓ (पात्र)" : `${r.eligibility_status}`;
    eligStatusEl.className = `text-base font-bold ${isEligible ? "text-primary" : "text-secondary"}`;
    eligIconBox.className = `w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
      isEligible ? "bg-primary text-on-primary" : "bg-secondary text-on-primary"
    }`;
    document.getElementById("detail-elig-note").textContent = r.eligibility_note || r.education_min;

    document.getElementById("detail-duration").textContent = r.duration;
    document.getElementById("detail-support").textContent = r.stipend_or_support;
    document.getElementById("detail-mode").textContent = r.mode;
    document.getElementById("detail-edu").textContent = r.education_min;

    document.getElementById("detail-reasons").innerHTML = (r.reasons || [])
      .map((rs) => `<li>${escapeHtml(rs)}</li>`)
      .join("");

    const steps = parseApplySteps(r.apply_steps);
    document.getElementById("detail-steps").innerHTML = steps
      .map(
        (st, i) => `
        <div class="p-4 rounded-xl bg-surface-container-high flex flex-col gap-2">
          <span class="w-7 h-7 rounded-full ${i === 0 ? "bg-primary text-on-primary" : "bg-surface-container-lowest text-on-surface"} font-bold flex items-center justify-center text-xs">
            ${i + 1}
          </span>
          <p class="text-sm text-on-surface leading-relaxed">${escapeHtml(st)}</p>
        </div>`
      )
      .join("");

    const applyLink = document.getElementById("detail-apply-link");
    applyLink.href = r.apply_url || "https://www.skillindiadigital.gov.in/";
  }

  function renderSession(data, speakLatest = true) {
    latestSessionData = data;
    sessionId = data.session_id;
    stageBadge.textContent = `Stage: ${data.stage.charAt(0).toUpperCase() + data.stage.slice(1)}`;

    // Chat messages
    chatLog.innerHTML = "";
    data.messages.forEach((m) => {
      const isUser = m.role === "user";
      const wrap = document.createElement("div");
      wrap.className = isUser ? "flex flex-col items-end gap-1" : "flex flex-col items-start gap-1";

      const roleLabel = document.createElement("span");
      roleLabel.className = "text-[11px] font-semibold text-on-surface-variant px-1";
      roleLabel.textContent = isUser ? "Worker" : "KaushalVaani AI";

      const bubble = document.createElement("div");
      bubble.className = isUser
        ? "max-w-[85%] rounded-2xl rounded-tr-sm bg-surface-container-high text-on-surface px-4 py-2.5 text-sm sm:text-base shadow"
        : "max-w-[90%] rounded-2xl rounded-tl-sm bg-surface-container text-on-surface px-4 py-3 text-sm sm:text-base shadow border border-outline-variant/30";
      bubble.innerHTML = formatRichText(m.text);

      wrap.appendChild(roleLabel);
      wrap.appendChild(bubble);
      chatLog.appendChild(wrap);
    });
    chatLog.scrollTop = chatLog.scrollHeight;

    const lastMsg = data.messages[data.messages.length - 1];
    if (speakLatest && lastMsg && lastMsg.role === "assistant") {
      speakText(lastMsg.text, data.lang);
    }

    // Profile
    const p = data.profile || {};
    document.getElementById("prof-exp").textContent =
      p.experience_years !== null && p.experience_years !== undefined ? `${p.experience_years} years` : "Not specified yet";
    document.getElementById("prof-edu").textContent = p.education_level || "Not specified";
    document.getElementById("prof-goal").textContent = p.goal || "Listening...";

    const toolsEl = document.getElementById("prof-tools");
    if (p.tools_detected && p.tools_detected.length) {
      toolsEl.innerHTML = p.tools_detected
        .map((t) => `<span class="px-2 py-0.5 rounded bg-surface-container-high text-on-surface text-xs font-medium">${escapeHtml(t)}</span>`)
        .join("");
    } else {
      toolsEl.textContent = "—";
    }

    // Mapped NSQF skills
    const skills = data.mapped_skills || [];
    if (!skills.length) {
      nsqfBadge.textContent = "NSQF Ready";
      skillsList.innerHTML =
        '<p class="text-sm text-on-surface-variant col-span-full">Tell KaushalVaani about your work to see structured NSQF skill categories.</p>';
    } else {
      nsqfBadge.textContent = `NSQF Level ${skills[0].nsqf_level} • ${skills[0].code}`;
      skillsList.innerHTML = skills
        .map(
          (s) => `
          <div class="p-3.5 rounded-xl bg-surface-container border border-outline-variant/30 flex flex-col gap-2">
            <div class="flex items-start justify-between gap-2">
              <div>
                <p class="text-sm font-bold text-on-surface">${escapeHtml(s.name)}</p>
                <p class="text-xs text-on-surface-variant">${escapeHtml(s.sector)} • ${escapeHtml(s.code)} • Level ${s.nsqf_level}</p>
              </div>
              <span class="px-2 py-0.5 rounded-full bg-primary/15 text-primary text-xs font-bold shrink-0">${s.confidence_pct}%</span>
            </div>
            <div class="w-full h-1.5 rounded-full bg-surface-container-high overflow-hidden">
              <div class="h-full bg-primary rounded-full" style="width:${s.confidence_pct}%"></div>
            </div>
          </div>`
        )
        .join("");
    }

    // Render recommendations inline below whenever available
    const hasRecs = Boolean(data.recommendations && data.recommendations.length);
    if (hasRecs) {
      showDetails(selectedRecIdx < data.recommendations.length ? selectedRecIdx : 0);
    } else {
      recommendationsSection.classList.add("hidden");
    }
  }

  async function startSession(lang) {
    lastSpokenText = "";
    selectedRecIdx = 0;
    recommendationsSection.classList.add("hidden");
    const res = await fetch("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lang: lang || langSelect.value }),
    });
    const data = await res.json();
    renderSession(data, false);
  }

  async function sendTurn(text) {
    if (!text.trim()) return;
    setStatus("Thinking...", true);
    const res = await fetch("/api/session/turn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        text,
        lang: langSelect.value,
      }),
    });
    const data = await res.json();
    renderSession(data, true);
    setStatus("Ready — tap the mic to speak in your language, or type below.", false);
  }

  // Circular Mic Button: Click to start recording, click again to stop & transcribe (Groq Whisper)
  function setMicRecordingUI(recording) {
    micBtn.setAttribute("aria-pressed", String(recording));
    if (recording) {
      micBtn.classList.add("ring-4", "ring-primary/40", "scale-105");
      micIcon.textContent = "stop";
      micLabel.textContent = "Recording... Tap to Stop / रोकने के लिए दबाएं";
    } else {
      micBtn.classList.remove("ring-4", "ring-primary/40", "scale-105");
      micIcon.textContent = "mic";
      micLabel.textContent = "Tap & Speak / माइक दबाएं और बोलें";
    }
  }

  async function toggleRecordClip() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      setStatus("Finishing recording...", true);
      setTimeout(() => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
          mediaRecorder.stop();
        }
      }, 220);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Audio recording is not supported in this browser.", false);
      return;
    }
    stopSpeaking();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      recordedChunks = [];
      let peakLevel = 0;
      let audioCtx = null;
      let levelTimer = null;

      try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        const buf = new Uint8Array(analyser.frequencyBinCount);
        levelTimer = setInterval(() => {
          analyser.getByteTimeDomainData(buf);
          let maxDev = 0;
          for (let i = 0; i < buf.length; i++) {
            const dev = Math.abs(buf[i] - 128);
            if (dev > maxDev) maxDev = dev;
          }
          if (maxDev > peakLevel) peakLevel = maxDev;
          const levelLabel = maxDev > 6 ? "Voice detected" : "Very quiet (speak closer)";
          setStatus(`Recording... ${levelLabel} — Tap mic again to stop & send.`, true);
        }, 200);
      } catch {
        // Optional meter
      }

      try {
        mediaRecorder = new MediaRecorder(stream, { audioBitsPerSecond: 128000 });
      } catch {
        mediaRecorder = new MediaRecorder(stream);
      }
      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordedChunks.push(e.data);
      };
      mediaRecorder.onstop = async () => {
        if (levelTimer) clearInterval(levelTimer);
        if (audioCtx) audioCtx.close().catch(() => {});
        stream.getTracks().forEach((t) => t.stop());
        setMicRecordingUI(false);
        if (peakLevel < 3) {
          setStatus("Microphone recorded only silence. Check Windows Sound Input / mic selection.", false);
          return;
        }
        const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        setStatus("Transcribing audio clip...", true);
        const fd = new FormData();
        fd.append("audio", blob, "voice.webm");
        fd.append("session_id", sessionId || "");
        fd.append("lang", langSelect.value);
        try {
          const res = await fetch("/api/session/audio", { method: "POST", body: fd });
          const data = await res.json();
          if (data.session) {
            renderSession(data.session, true);
            setStatus(`Transcribed: "${data.transcription.text}"`, false);
          } else {
            setStatus(data.transcription?.message || "Audio transcription unavailable.", false);
          }
        } catch (err) {
          setStatus(`Upload failed: ${err.message || err}`, false);
        }
      };
      mediaRecorder.start();
      setMicRecordingUI(true);
      setStatus("Recording... Tap mic again to stop & send.", true);
    } catch (err) {
      setMicRecordingUI(false);
      setStatus(`Mic access error: ${err.message || err}`, false);
    }
  }

  micBtn.addEventListener("click", toggleRecordClip);

  textForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const val = textInput.value.trim();
    if (!val) return;
    textInput.value = "";
    await sendTurn(val);
  });

  ttsToggle.addEventListener("click", () => {
    ttsEnabled = !ttsEnabled;
    ttsToggle.setAttribute("aria-pressed", String(ttsEnabled));
    ttsIcon.textContent = ttsEnabled ? "volume_up" : "volume_off";
    ttsLabel.textContent = ttsEnabled ? "Voice On" : "Voice Off";
    if (!ttsEnabled) {
      stopSpeaking();
    }
  });

  langSelect.addEventListener("change", () => startSession(langSelect.value));
  resetBtn.addEventListener("click", () => startSession(langSelect.value));

  startSession(langSelect.value);
})();
