"""
KaushalVaani — Streamlit App
Voice-Based Livelihood Mapping & Skilling Recommendation Agent
"""

from __future__ import annotations

import asyncio
import os
import uuid
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ── 1. Load env (local .env file) ─────────────────────────────────────
load_dotenv()

# ── 2. Inject Streamlit Cloud secrets into env ─────────────────────────
if hasattr(st, "secrets"):
    for k in ["GROQ_API_KEY", "GEMINI_API_KEY"]:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])

# ── 3. Page config (MUST be first Streamlit call) ─────────────────────
st.set_page_config(
    page_title="KaushalVaani | कौशलवाणी",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 4. Import backend services ─────────────────────────────────────────
from app.services.conversation import (
    ConversationSession,
    GREETINGS,
    SUPPORTED_LANGUAGES,
    DEMO_SCENARIOS,
    SESSIONS,
    process_turn,
    transcribe_audio_bytes,
)

# ══════════════════════════════════════════════════════════════════════
# CSS — dark theme
# ══════════════════════════════════════════════════════════════════════
st.markdown("""<style>
html, body, .stApp { background:#101419 !important; color:#e2e8f0; }
[data-testid="stSidebar"]  { background:#141c28 !important; border-right:1px solid #2a3545; }
[data-testid="stHeader"]   { background:#101419 !important; }
h1,h2,h3                   { color:#4edea3 !important; }

/* buttons */
.stButton>button {
    background:linear-gradient(135deg,#4edea3,#38c48d)!important;
    color:#101419!important; font-weight:700!important;
    border:none!important; border-radius:12px!important;
}
.stButton>button:hover { opacity:.85!important; }

/* inputs */
.stTextInput>div>div>input {
    background:#1a2130!important; color:#e2e8f0!important;
    border:1px solid #2a3545!important; border-radius:10px!important;
}
.stSelectbox>div>div { background:#1a2130!important; }

/* chat bubbles */
.chat-user {
    background:#1e2d40; border:1px solid #2a3545;
    border-radius:16px 16px 4px 16px;
    padding:12px 16px; margin:5px 0 5px 15%;
    font-size:.93rem; line-height:1.55;
}
.chat-ai {
    background:#1a2130; border:1px solid #4edea340;
    border-radius:16px 16px 16px 4px;
    padding:12px 16px; margin:5px 15% 5px 0;
    font-size:.93rem; line-height:1.55;
}
.chat-lbl-u { text-align:right; font-size:.7rem; color:#8899aa; margin-bottom:2px; }
.chat-lbl-a { font-size:.7rem; color:#4edea3; margin-bottom:2px; }

/* cards */
.info-card {
    background:#1a2130; border:1px solid #2a3545;
    border-radius:12px; padding:12px 16px; margin-bottom:8px;
}
.info-label { font-size:.72rem; color:#8899aa; font-weight:600;
              text-transform:uppercase; letter-spacing:.05em; }
.info-value { font-size:.97rem; color:#e2e8f0; font-weight:600; margin-top:3px; }

/* skill bar */
.skill-row {
    background:#1a2130; border:1px solid #2a3545;
    border-radius:10px; padding:10px 14px; margin-bottom:8px;
}
.pill {
    display:inline-block; background:#4edea320; color:#4edea3;
    border:1px solid #4edea340; border-radius:20px;
    padding:2px 9px; font-size:.75rem; font-weight:700; margin:2px;
}

/* rec card */
.rec-card {
    background:#1a2130; border:1px solid #4edea340;
    border-radius:14px; padding:16px; margin-bottom:12px;
}
</style>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════
_TTS_VOICES = {
    "hi-IN": "hi-IN-MadhurNeural",
    "mr-IN": "mr-IN-AarohiNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "te-IN": "te-IN-MohanNeural",
    "bn-IN": "bn-IN-BashkarNeural",
    "en-IN": "en-IN-NeerjaExpressive",
}


async def _tts_bytes(text: str, lang: str) -> bytes:
    import edge_tts, io
    voice = _TTS_VOICES.get(lang, "hi-IN-MadhurNeural")
    buf   = io.BytesIO()
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


def play_tts(text: str, lang: str):
    if not st.session_state.get("tts_on", True) or not text:
        return
    try:
        clean = re.sub(r"https?://\S+", "", text.replace("**", "")).strip()[:600]
        data  = asyncio.run(_tts_bytes(clean, lang))
        if data:
            st.audio(data, format="audio/mp3", autoplay=True)
    except Exception:
        pass


def new_session(lang: str) -> ConversationSession:
    sess = ConversationSession(session_id=str(uuid.uuid4()), lang=lang)
    sess.messages.append({"role": "assistant", "text": GREETINGS.get(lang, GREETINGS["hi-IN"])})
    SESSIONS[sess.session_id] = sess
    return sess


def _proc(text: str):
    """Call process_turn and update st.session_state.session."""
    sess: ConversationSession = st.session_state.session
    process_turn(sess.session_id, text.strip(), st.session_state.lang)
    st.session_state.session = SESSIONS.get(sess.session_id, sess)
    last_ai = next(
        (m["text"] for m in reversed(st.session_state.session.messages) if m["role"] == "assistant"),
        None,
    )
    if last_ai and st.session_state.get("tts_on", True):
        st.session_state.pending_tts = last_ai


# ══════════════════════════════════════════════════════════════════════
# State init
# ══════════════════════════════════════════════════════════════════════
if "lang" not in st.session_state:
    st.session_state.lang = "hi-IN"
    st.session_state.tts_on = True
    st.session_state.session = new_session("hi-IN")
    st.session_state.pending_tts = None
    st.session_state.last_audio_hash = None


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎙️ KaushalVaani")
    st.caption("कौशलवाणी — The Voice of Skills")
    st.divider()

    lang_map  = {l["label"]: l["code"] for l in SUPPORTED_LANGUAGES}
    cur_label = next(l["label"] for l in SUPPORTED_LANGUAGES if l["code"] == st.session_state.lang)
    sel_label = st.selectbox("🌐 Language / भाषा", list(lang_map.keys()),
                              index=list(lang_map.keys()).index(cur_label))
    sel_code  = lang_map[sel_label]
    if sel_code != st.session_state.lang:
        st.session_state.lang    = sel_code
        st.session_state.session = new_session(sel_code)
        st.rerun()

    tts_label = "🔊 Voice On" if st.session_state.tts_on else "🔇 Voice Off"
    if st.button(tts_label, use_container_width=True):
        st.session_state.tts_on = not st.session_state.tts_on
        st.rerun()

    st.divider()

    # Profile card in sidebar
    p  = st.session_state.session.profile
    st.markdown("**👤 Profile**")
    exp = p.get("experience_years")
    st.markdown(f"""
    <div class="info-card">
      <div class="info-label">Experience</div>
      <div class="info-value">{"—" if exp is None else f"{exp} yrs"}</div>
    </div>
    <div class="info-card">
      <div class="info-label">Education</div>
      <div class="info-value">{p.get("education_level") or "—"}</div>
    </div>
    <div class="info-card">
      <div class="info-label">Goal</div>
      <div class="info-value">{p.get("goal") or "Listening…"}</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"**Stage:** `{st.session_state.session.stage.capitalize()}`")

    st.divider()

    # Demo scenarios
    st.markdown("**🎭 Try a Demo**")
    for d in DEMO_SCENARIOS:
        if st.button(f"▶ {d['title']}", key=f"demo_{d['id']}", use_container_width=True):
            st.session_state.lang    = d["lang"]
            st.session_state.session = new_session(d["lang"])
            for turn in d["turns"]:
                _proc(turn)
            st.rerun()

    st.divider()
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.session = new_session(st.session_state.lang)
        st.rerun()

    st.caption("[🔗 GitHub](https://github.com/Madhur-Pratap-Singh/KaushalVaani)")


# ══════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:.6rem 0 .3rem">
  <h1 style="margin:0;font-size:2rem">🎙️ KaushalVaani &nbsp;|&nbsp; कौशलवाणी</h1>
  <p style="color:#8899aa;margin:4px 0 0;font-size:.9rem">
    Voice-Based Livelihood Mapping &amp; Skilling Recommendation Agent for Rural India 🇮🇳
  </p>
</div>
""", unsafe_allow_html=True)

sess: ConversationSession = st.session_state.session
col_left, col_right = st.columns([3, 2], gap="large")

# ── LEFT — Chat ────────────────────────────────────────────────────────
with col_left:
    st.markdown("### 💬 Conversation")

    with st.container(height=400, border=False):
        for m in sess.messages:
            if m["role"] == "user":
                st.markdown(f'<div class="chat-lbl-u">Worker</div>'
                            f'<div class="chat-user">{m["text"]}</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-lbl-a">🤖 KaushalVaani AI</div>'
                            f'<div class="chat-ai">{m["text"]}</div>',
                            unsafe_allow_html=True)

    # Play pending TTS after rerun
    if st.session_state.get("pending_tts"):
        play_tts(st.session_state.pending_tts, sess.lang)
        st.session_state.pending_tts = None

    # Voice input (native Streamlit audio_input)
    st.markdown("#### 🎤 Voice Input")
    audio_file = st.audio_input("Tap mic to record / बोलने के लिए माइक दबाएं", key=f"mic_{sess.session_id}")
    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        import hashlib
        audio_hash = hashlib.md5(audio_bytes).hexdigest()
        if audio_hash != st.session_state.get("last_audio_hash"):
            st.session_state.last_audio_hash = audio_hash
            if len(audio_bytes) > 2000:
                with st.spinner("🔄 Transcribing with Groq Whisper…"):
                    result = transcribe_audio_bytes(
                        audio_bytes,
                        mime_type="audio/wav",
                        lang=sess.lang,
                    )
                if result.get("ok") and result.get("text"):
                    st.success(f'📝 Heard: *"{result["text"]}"*')
                    _proc(result["text"])
                    st.rerun()
                else:
                    st.warning(result.get("message", "Could not transcribe. Try again."))
            else:
                st.info("🔇 Too short — speak for 2–4 seconds and stop.")

    # Text input
    st.markdown("#### ⌨️ Or Type")
    with st.form("txt", clear_on_submit=True):
        user_text = st.text_input("", placeholder="e.g. Main kisan hun, 3 saal ka anubhav hai",
                                  label_visibility="collapsed")
        if st.form_submit_button("Send ➤", use_container_width=True) and user_text.strip():
            _proc(user_text.strip())
            st.rerun()


# ── RIGHT — Skills + Profile ───────────────────────────────────────────
with col_right:
    st.markdown("### 👤 Profile")
    p   = sess.profile
    exp = p.get("experience_years")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="info-card">
          <div class="info-label">Experience</div>
          <div class="info-value">{"—" if exp is None else f"{exp} yrs"}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="info-card">
          <div class="info-label">Education</div>
          <div class="info-value">{p.get("education_level") or "—"}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="info-card">
      <div class="info-label">Goal</div>
      <div class="info-value">{p.get("goal") or "Listening…"}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("### 🗺️ NSQF Skills")
    skills = sess.mapped_skills
    if not skills:
        st.info("Mention your work to map skills here.")
    else:
        for s in skills:
            pct = s.get("confidence_pct", int(s.get("confidence", 0) * 100))
            st.markdown(f"""<div class="skill-row">
              <div style="display:flex;justify-content:space-between">
                <div>
                  <div style="font-weight:700;color:#e2e8f0">{s['name']}</div>
                  <div style="font-size:.75rem;color:#8899aa">{s['sector']} · {s['code']} · Lvl {s['nsqf_level']}</div>
                </div>
                <span class="pill">{pct}%</span>
              </div>
              <div style="margin-top:8px;background:#0d1117;border-radius:6px;height:5px">
                <div style="width:{pct}%;height:5px;background:#4edea3;border-radius:6px"></div>
              </div>
            </div>""", unsafe_allow_html=True)


# ── Recommendations — full width ───────────────────────────────────────
if sess.recommendations:
    st.markdown("---")
    st.markdown("## 🎯 Recommended Skilling Programs")
    for i, r in enumerate(sess.recommendations):
        elig_ok = r.get("eligibility_status") == "Eligible"
        with st.expander(
            f"#{i+1}  {r['name']}  •  {r['match_pct']}% match"
            + ("  ✅" if elig_ok else ""),
            expanded=(i == 0),
        ):
            cl, cr = st.columns([2, 1])
            with cl:
                st.markdown(f"**{r.get('ministry_or_scheme','')}**")
                st.write(r.get("summary", ""))
                if r.get("reasons"):
                    st.markdown("**Why recommended:**")
                    for rsn in r["reasons"]:
                        st.markdown(f"- {rsn}")
            with cr:
                elig_col = "#4edea3" if elig_ok else "#f5c842"
                st.markdown(
                    f'<div style="color:{elig_col};font-weight:700;font-size:1.05rem">'
                    f'{"✅ Eligible" if elig_ok else r.get("eligibility_status","")}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"⏱ **Duration:** {r.get('duration','—')}")
                st.markdown(f"💰 **Support:** {r.get('stipend_or_support','—')}")
                st.markdown(f"📍 **Mode:** {r.get('mode','—')}")

            steps = r.get("apply_steps_hi") or r.get("apply_steps") or ""
            if steps:
                st.markdown("**📋 How to Apply:**")
                for step in re.split(r"\s*(?=\d+\.\s)", steps.strip()):
                    if step.strip():
                        st.markdown(f"  {step.strip()}")

            if r.get("apply_url"):
                st.link_button("🔗 Apply Now", r["apply_url"])
