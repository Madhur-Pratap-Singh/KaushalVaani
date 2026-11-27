"""Conversational intake agent for voice-first livelihood mapping."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.data.skilling_programs import SKILLING_PROGRAMS
from app.services.agentic_rag import run_agentic_rag_turn
from app.services.recommender import recommend_programs
from app.services.skill_mapper import map_text_to_nsqf

SUPPORTED_LANGUAGES: list[dict[str, str]] = [
    {"code": "hi-IN", "label": "हिन्दी (Hindi)", "short": "हिन्दी"},
    {"code": "mr-IN", "label": "मराठी (Marathi)", "short": "मराठी"},
    {"code": "ta-IN", "label": "தமிழ் (Tamil)", "short": "தமிழ்"},
    {"code": "te-IN", "label": "తెలుగు (Telugu)", "short": "తెలుగు"},
    {"code": "bn-IN", "label": "বাংলা (Bengali)", "short": "বাংলা"},
    {"code": "en-IN", "label": "English (India)", "short": "English"},
]

GREETINGS: dict[str, str] = {
    "hi-IN": "नमस्ते! मैं कौशलवाणी हूँ। आप अभी क्या काम करते हैं? कृपया अपनी भाषा में बताइए।",
    "mr-IN": "नमस्कार! मी कौशलवाणी आहे. तुम्ही सध्या कोणते काम करता? कृपया तुमच्या भाषेत सांगा.",
    "ta-IN": "வணக்கம்! நான் கௌசல்வாணி. நீங்கள் இப்போது என்ன வேலை செய்கிறீர்கள்? உங்கள் மொழியில் சொல்லுங்கள்.",
    "te-IN": "నమస్కారం! నేను కౌశల్‌వాణిని. మీరు ప్రస్తుతం ఏ పని చేస్తున్నారు? మీ భాషలో చెప్పండి.",
    "bn-IN": "নমস্কার! আমি কৌশলবাণী। আপনি এখন কী কাজ করেন? দয়া করে আপনার নিজের ভাষায় বলুন।",
    "en-IN": "Namaste! I am KaushalVaani. What kind of work do you currently do?",
}

DEMO_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "electrician_hi",
        "title": "Rural Electrician Helper (Hindi)",
        "lang": "hi-IN",
        "turns": [
            "मैं पिछले 4 साल से गांव में घरों की बिजली वायरिंग, पंखा और स्विच बोर्ड लगाने का काम कर रहा हूँ।",
            "मैंने 8वीं तक पढ़ाई की है, अब मुझे सरकारी सर्टिफिकेट चाहिए और सोलर पैनल का काम सीखना है।",
        ],
    },
    {
        "id": "tailor_hi",
        "title": "Tailor & SHG Artisan (Hindi)",
        "lang": "hi-IN",
        "turns": [
            "मैं घर पर सिलाई मशीन से ब्लाउज और सूट सिलती हूँ, 3 साल का अनुभव है।",
            "मैं पढ़ी-लिखी नहीं हूँ, लेकिन अपना सिलाई का काम बढ़ाने के लिए लोन और अच्छी मशीन चाहती हूँ।",
        ],
    },
    {
        "id": "mason_ta",
        "title": "Construction Helper / Mason (Tamil)",
        "lang": "ta-IN",
        "turns": [
            "நான் 5 வருடமாக கட்டிட வேலை, சிமெண்ட் பூச்சு மற்றும் டைல்ஸ் ஒட்டும் வேலை செய்கிறேன்.",
            "எனக்கு அரசாங்க சான்றிதழ் மற்றும் சொந்தமாக வேலை செய்ய கருவிகள் வேண்டும்.",
        ],
    },
    {
        "id": "farmer_mr",
        "title": "Smallholder Farmer & Dairy (Marathi)",
        "lang": "mr-IN",
        "turns": [
            "मी शेती करतो आणि माझ्याकडे 3 गाई आहेत, दुग्धव्यवसाय करतो.",
            "मला आधुनिक शेती, सेंद्रिय खत आणि डेअरी लोन बद्दल प्रशिक्षण हवे आहे.",
        ],
    },
    {
        "id": "mechanic_en",
        "title": "Two-Wheeler Mechanic (Hinglish/English)",
        "lang": "en-IN",
        "turns": [
            "I have been repairing bikes, scooters and puncture in a small roadside garage for 2 years.",
            "I passed 10th class and want to learn EV e-rickshaw repair or get a certificate for a better job.",
        ],
    },
]

_WORD_NUMBERS = {
    "one": 1, "ek": 1, "एक": 1, "two": 2, "do": 2, "दो": 2, "three": 3, "teen": 3, "तीन": 3,
    "four": 4, "char": 4, "चार": 4, "five": 5, "paanch": 5, "पांच": 5, "पाँच": 5,
    "six": 6, "chhah": 6, "छह": 6, "seven": 7, "saat": 7, "सात": 7, "eight": 8, "aath": 8, "आठ": 8,
    "ten": 10, "das": 10, "दस": 10,
}


@dataclass
class ConversationSession:
    session_id: str
    lang: str = "hi-IN"
    messages: list[dict[str, str]] = field(default_factory=list)
    profile: dict[str, Any] = field(
        default_factory=lambda: {
            "occupation_summary": "",
            "experience_years": None,
            "education_level": None,
            "goal": None,
            "tools_detected": [],
        }
    )
    mapped_skills: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    agent_trace: list[dict[str, Any]] = field(default_factory=list)
    stage: str = "intake"  # "intake" -> "follow_up" -> "recommended"


SESSIONS: dict[str, ConversationSession] = {}


_SCHEME_ALIASES: dict[str, list[str]] = {
    "ddu_gky": ["ddu", "ddu-gky", "ddugky", "deen dayal", "दीन दयाल", "दिन दयाल", "उपाध्याय", "उपाध्या", "ग्रामीण कौशल्या", "ग्रामिर"],
    "pmkvy_rpl": ["rpl", "pmkvy", "कौशल विकास", "pradhan mantri kaushal"],
    "pm_vishwakarma": ["vishwakarma", "विश्वकर्मा"],
    "rseti_self_employment": ["rseti", "आरसेटी", "rural self employment"],
    "nrlm_lakhpati_didi": ["lakhpati", "nrlm", "लखपति", "आजीविका"],
    "pm_fme_food_shg": ["pm-fme", "pmfme", "fme", "खाद्य प्रसंस्करण"],
    "surya_mitra_nise": ["surya mitra", "suryamitra", "सूर्य मित्र", "सूर्यमित्र"],
    "kvk_agri_modernization": ["kvk", "krishi vigyan", "कृषि विज्ञान"],
    "jss_women_grassroots": ["jan shikshan", "jss", "जन शिक्षण"],
    "skill_india_digital_apprenticeship": ["apprenticeship", "naps", "अप्रेंटिस"],
}


def _find_mentioned_program(text: str) -> dict[str, Any] | None:
    lower = text.lower()
    for pid, aliases in _SCHEME_ALIASES.items():
        if any(a in lower for a in aliases):
            for p in SKILLING_PROGRAMS:
                if p["id"] == pid:
                    return dict(p)
    for p in SKILLING_PROGRAMS:
        if p["short_name"].lower() in lower or p["name"].lower() in lower:
            return dict(p)
    return None


def _is_question_text(text: str) -> bool:
    lower = text.lower()
    return (
        "?" in text
        or any(
            w in lower
            for w in [
                "क्या है", "कैसे", "बताओ", "बताइए", "योग्यता", "आवेदन",
                "what is", "how to", "explain", "tell me", "eligible", "eligibility", "apply",
            ]
        )
    )


def _extract_profile_updates(text: str, profile: dict[str, Any]) -> None:
    lower = text.lower()

    # Accumulate occupation text
    prev = profile.get("occupation_summary", "")
    profile["occupation_summary"] = (prev + " " + text).strip()

    # Extract years of experience
    m = re.search(
        r"(\d+)\s*(?:years?|yrs?|saal|sal|साल|वर्ष|वर्षे|வருடம்|வருடமாக|సంవత్సరాలు|বছর)",
        lower,
    )
    if m:
        profile["experience_years"] = int(m.group(1))
    else:
        for word, val in _WORD_NUMBERS.items():
            if re.search(rf"\b{re.escape(word)}\b\s*(?:years?|yrs?|saal|साल)", lower):
                profile["experience_years"] = val
                break

    # Extract education level
    if any(w in lower for w in ["illiterate", "no formal", "पढ़ी-लिखी नहीं", "पढ़ा नहीं", "अनपढ़", "निरक्षर", "school nahi"]):
        profile["education_level"] = "No formal schooling"
    elif any(w in lower for w in ["graduate", "b.a", "b.sc", "b.com", "college", "degree", "ग्रेजुएट", "स्नातक"]):
        profile["education_level"] = "Graduate"
    elif any(w in lower for w in ["12th", "12वीं", "barahvi", "12 class", "class 12", "intermediate", "twelve"]):
        profile["education_level"] = "12th pass"
    elif any(w in lower for w in ["10th", "10वीं", "dasvi", "10 class", "class 10", "matric", "ssc", "tenth"]):
        profile["education_level"] = "10th pass"
    elif any(w in lower for w in ["8th", "8वीं", "aathvi", "8 class", "eighth"]):
        profile["education_level"] = "8th pass"
    elif any(w in lower for w in ["5th", "5वीं", "paanchvi", "fifth"]):
        profile["education_level"] = "5th pass"

    # Extract goal
    goals: list[str] = []
    if profile.get("goal"):
        goals.extend(g.strip() for g in str(profile["goal"]).split(",") if g.strip())
    if any(w in lower for w in ["certificate", "sarkari", "rpl", "सर्टिफिकेट", "प्रमाणपत्र", "சான்றிதழ்"]):
        goals.append("Government NSQF Certificate (RPL)")
    if any(w in lower for w in ["loan", "business", "own", "apna", "toolkit", "customer", "grow", "expand", "entrepreneur", "लोन", "अपना काम", "व्यापार", "व्यवसाय", "कमाई", "ग्राहक", "करुवிகள்", "सोलर"]):
        goals.append("Grow business, customers or get loan/toolkit")
    if any(w in lower for w in ["job", "naukri", "salary", "placement", "नौकरी", "कंपनी", "काम चाहिए"]):
        goals.append("Better job & placement")
    if any(w in lower for w in ["learn", "seekh", "training", "apply", "form", "सीखना", "प्रशिक्षण", "ट्रेनिंग", "फॉर्म", "आवेदन", "शिकायचे", "கற்று"]):
        goals.append("Training & program enrollment")
    if goals:
        profile["goal"] = ", ".join(dict.fromkeys(goals))


def _build_followup_or_summary(session: ConversationSession, next_slot: str = "occupation") -> str:
    lang = session.lang
    is_hi = lang.startswith("hi")
    skills = session.mapped_skills
    prof = session.profile

    if next_slot == "occupation" or not skills:
        if is_hi:
            return "नमस्ते! आप अभी क्या काम करते हैं और रोज़ किस तरह का काम (या कौन से औज़ार/मशीन) इस्तेमाल करते हैं?"
        return "Hello! What kind of work do you currently do, and what tools, crops, or machines do you use?"

    top_skill = skills[0]

    if next_slot == "experience":
        if is_hi:
            return f"अच्छा, आपका काम **{top_skill['name_hi']}** ({top_skill['code']}) से जुड़ा है। आप यह काम कितने साल से कर रहे हैं?"
        return f"Got it—your work maps to **{top_skill['name']}** ({top_skill['code']}). How many years of experience do you have?"

    if next_slot == "education":
        if is_hi:
            return "बहुत बढ़िया! आपने कहाँ तक पढ़ाई की है (जैसे 5वीं, 8वीं, 10वीं, 12वीं, या कोई औपचारिक पढ़ाई नहीं)? इससे सही योजना चुनने में मदद मिलेगी।"
        return "Thanks! What is your education level (e.g., 5th, 8th, 10th, 12th, or no formal schooling)? This helps check scheme eligibility."

    if next_slot == "goal":
        if is_hi:
            return "ठीक है! आप आगे क्या चाहते हैं — सरकारी सर्टिफिकेट (RPL), नई ट्रेनिंग, नौकरी, या अपना काम बढ़ाने के लिए लोन/टूलकिट?"
        return "Great! What is your main goal—a government skill certificate, new training, a job, or a loan/toolkit for your own business?"

    latest_user_text = next((m["text"] for m in reversed(session.messages) if m["role"] == "user"), "")
    mentioned_prog = _find_mentioned_program(latest_user_text)
    if next_slot == "complete" and mentioned_prog:
        url = mentioned_prog.get("apply_url", "https://www.skillindiadigital.gov.in/")
        if is_hi:
            return (
                f"**{mentioned_prog['name']}**: {mentioned_prog['summary_hi']} "
                f"पात्रता: {mentioned_prog['education_min']}। लाभ: {mentioned_prog['stipend_or_support']}। "
                f"आवेदन लिंक: {url}"
            )
        return (
            f"**{mentioned_prog['name']}**: {mentioned_prog['summary_en']} "
            f"Eligibility: {mentioned_prog['education_min']}. Support: {mentioned_prog['stipend_or_support']}. "
            f"Apply: {url}"
        )

    recs = session.recommendations
    if recs:
        top_rec = recs[0]
        if is_hi:
            return (
                f"मैंने आपकी जानकारी के आधार पर **{top_skill['name_hi']}** (NSQF स्तर {top_skill['nsqf_level']}) और "
                f"**{top_rec['short_name']}** योजना चुनी है। अब आप पूरी जानकारी और आवेदन लिंक देख सकते हैं।"
            )
        return (
            f"Based on your profile, I mapped your skills to **{top_skill['name']}** (NSQF Level {top_skill['nsqf_level']}) "
            f"and matched **{top_rec['short_name']}**. Switching to your full recommendation details."
        )

    return "Thank you! I have updated your skill profile."


def create_session(lang: str = "hi-IN") -> ConversationSession:
    sid = str(uuid.uuid4())[:8]
    greeting = GREETINGS.get(lang, GREETINGS["hi-IN"])
    sess = ConversationSession(
        session_id=sid,
        lang=lang,
        messages=[{"role": "assistant", "text": greeting}],
    )
    SESSIONS[sid] = sess
    return sess


def process_turn(session_id: str, user_text: str, lang: str | None = None) -> ConversationSession:
    sess = SESSIONS.get(session_id)
    if sess is None:
        sess = create_session(lang or "hi-IN")
    if lang:
        sess.lang = lang

    cleaned = user_text.strip()
    if not cleaned:
        return sess

    sess.messages.append({"role": "user", "text": cleaned})
    if not (sess.stage == "recommended" and _is_question_text(cleaned)):
        _extract_profile_updates(cleaned, sess.profile)

    # Map cumulative occupation description to NSQF categories
    mapped = map_text_to_nsqf(sess.profile["occupation_summary"], top_k=3)
    sess.mapped_skills = [m.to_dict() for m in mapped]

    # Collect detected short keywords/tools only (never long sentences)
    tools: list[str] = []
    for m in mapped:
        for ev in m.matched_evidence:
            ev_clean = str(ev).strip()
            if ev_clean and len(ev_clean) <= 28 and ev_clean not in tools:
                tools.append(ev_clean)
    sess.profile["tools_detected"] = tools[:6]

    # Generate recommendations whenever we have at least 1 mapped skill
    if mapped:
        recs = recommend_programs(mapped, sess.profile, top_k=4)
        sess.recommendations = [r.to_dict(lang=sess.lang) for r in recs]

    # Determine the exact next missing intake slot in order:
    # 1. occupation (mapped skill) -> 2. experience_years -> 3. education_level -> 4. goal -> 5. recommended
    user_turns = sum(1 for m in sess.messages if m["role"] == "user")
    has_exp = sess.profile.get("experience_years") is not None
    has_edu = bool(sess.profile.get("education_level"))
    has_goal = bool(sess.profile.get("goal"))

    if not mapped:
        sess.stage = "intake"
        next_slot = "occupation"
    elif not has_exp:
        sess.stage = "follow_up"
        next_slot = "experience"
    elif not has_edu and user_turns < 4:
        sess.stage = "follow_up"
        next_slot = "education"
    elif not has_goal and user_turns < 5:
        sess.stage = "follow_up"
        next_slot = "goal"
    else:
        sess.stage = "recommended"
        next_slot = "complete"

    # Run autonomous Agentic RAG tool-calling loop first; fall back gracefully if unavailable
    rag_reply, trace = run_agentic_rag_turn(sess, next_slot)
    sess.agent_trace = trace
    reply = rag_reply or _try_groq_reply(sess, next_slot) or _try_gemini_reply(sess) or _build_followup_or_summary(sess, next_slot)
    # Guardrail: if occupation is still missing, never let the LLM skip ahead to experience/education/goal
    if next_slot == "occupation":
        r_low = reply.lower()
        if any(w in r_low for w in ["कितने साल", "साल से", "वर्ष", "experience", "years", "पढ़ाई", "education", "लक्ष्य", "goal"]):
            reply = _build_followup_or_summary(sess, "occupation")
    sess.messages.append({"role": "assistant", "text": reply})
    return sess


def _try_groq_reply(sess: ConversationSession, next_slot: str = "occupation") -> str | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        import requests

        history_text = "\n".join(f"{m['role']}: {m['text']}" for m in sess.messages[-6:])
        top_skill = sess.mapped_skills[0]["name"] if sess.mapped_skills else "Unknown yet"
        latest_user_text = next((m["text"] for m in reversed(sess.messages) if m["role"] == "user"), "")
        mentioned_prog = _find_mentioned_program(latest_user_text)
        top_rec = sess.recommendations[0] if sess.recommendations else None

        rec_parts = []
        if mentioned_prog:
            rec_parts.append(
                f"Scheme Asked About: {mentioned_prog['name']} ({mentioned_prog['ministry_or_scheme']}) | "
                f"Summary: {mentioned_prog.get('summary_hi') if sess.lang.startswith('hi') else mentioned_prog.get('summary_en')} | "
                f"Eligibility: {mentioned_prog['education_min']} | Support: {mentioned_prog['stipend_or_support']} | "
                f"Duration: {mentioned_prog['duration']} | Apply URL: {mentioned_prog.get('apply_url', 'https://www.skillindiadigital.gov.in/')} | "
                f"Steps: {mentioned_prog.get('apply_steps_hi') if sess.lang.startswith('hi') else mentioned_prog.get('apply_steps_en')}"
            )
        if top_rec:
            rec_parts.append(
                f"User's Top Recommended Program: {top_rec['name']} | Eligibility: {top_rec['eligibility_note']} | "
                f"Official Apply URL: {top_rec['apply_url']} | Steps: {top_rec['apply_steps']}"
            )
        rec_context = "\n".join(rec_parts) if rec_parts else "Top Program: None yet"

        slot_instruction = {
            "occupation": "Greet the user warmly (by name if given) and ask ONLY what work/occupation they currently do. Do NOT ask about experience, education, or goal yet.",
            "experience": "Acknowledge their occupation and ask ONLY how many years of experience they have.",
            "education": "Ask ONLY about their education/schooling level (e.g., 5th, 8th, 10th, 12th, or no formal schooling) to check eligibility.",
            "goal": "Ask ONLY what their goal is (government certificate/RPL, new skill training, job placement, or loan/toolkit for own business).",
            "complete": (
                "Answer the user's latest question directly and clearly! "
                "If they asked about a specific scheme (e.g. DDU-GKY, PMKVY, RSETI, PM Vishwakarma), explain what that scheme is, who is eligible, its benefits/support, and its official apply link—do NOT repeat their profile summary unless helpful. "
                "If they asked how to apply or about eligibility, include the exact Official Apply URL, eligibility status, and 2-3 simple steps. "
                "Only if they have not asked a specific question, briefly summarize their mapped skill and top recommended program."
            ),
        }.get(next_slot, "Respond naturally.")

        prompt = (
            f"You are KaushalVaani, a warm, respectful Indian skilling counselor speaking in {sess.lang}. "
            "Keep your reply concise (1-3 short sentences) and easy for a rural worker to understand. "
            f"Mapped NSQF Skill: {top_skill}. Extracted profile: {sess.profile}. {rec_context}.\n\n"
            f"Conversation:\n{history_text}\n\n"
            f"STRICT NEXT STEP ({next_slot}): {slot_instruction}"
        )
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "openai/gpt-oss-20b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.4,
                "max_tokens": 1200,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data["choices"][0]["message"]["content"] or "").strip() or None
    except Exception:
        return None


def _try_gemini_reply(sess: ConversationSession) -> str | None:
    if not os.getenv("GEMINI_API_KEY"):
        return None
    try:
        from google import genai

        client = genai.Client()
        history_text = "\n".join(f"{m['role']}: {m['text']}" for m in sess.messages[-6:])
        top_skill = sess.mapped_skills[0]["name"] if sess.mapped_skills else "Unknown yet"
        top_rec = sess.recommendations[0] if sess.recommendations else None
        rec_context = (
            f"Top Program: {top_rec['name']} | Eligibility: {top_rec['eligibility_note']} | "
            f"Official Apply URL: {top_rec['apply_url']} | Steps: {top_rec['apply_steps']}"
            if top_rec
            else "Top Program: None yet"
        )
        prompt = (
            f"You are KaushalVaani, a warm, respectful Indian skilling counselor speaking in {sess.lang}. "
            "Keep your reply concise (2-4 short sentences) and easy for a rural worker to understand. "
            f"Mapped NSQF Skill: {top_skill}. Extracted profile: {sess.profile}. {rec_context}.\n\n"
            f"Conversation:\n{history_text}\n\n"
            "Instructions:\n"
            "- If the user asks how to apply, about a form, or whether they are eligible, ALWAYS include the exact Official Apply URL, "
            "state clearly whether they are eligible based on their profile, and give 2-3 simple steps to fill the form.\n"
            "- Otherwise, ask 1 missing follow-up question (experience years, education, or goal) or summarize the top recommended program."
        )
        resp = client.interactions.create(model="gemini-4-hydrogen", input=prompt)
        return (resp.output_text or "").strip() or None
    except Exception:
        return None


def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str = "audio/webm", lang: str = "hi-IN") -> dict[str, Any]:
    """Transcribe uploaded audio using Groq Whisper (free tier) or Gemini 3.5 Transcribe."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            import requests

            ext = "webm"
            if "wav" in mime_type:
                ext = "wav"
            elif "mp3" in mime_type or "mpeg" in mime_type:
                ext = "mp3"
            elif "ogg" in mime_type:
                ext = "ogg"
            elif "mp4" in mime_type or "m4a" in mime_type:
                ext = "m4a"

            if len(audio_bytes) < 2000:
                return {
                    "ok": False,
                    "text": "",
                    "engine": "groq-whisper-large-v3-turbo",
                    "message": "Audio clip was too short. Hold/record for 2–5 seconds while speaking.",
                }

            iso_lang = (lang or "hi-IN").split("-")[0].lower()
            whisper_prompts = {
                "hi": "नमस्ते, मेरा नाम, काम, जनरल स्टोर, किराना दुकान, सिलाई, बिजली, खेती, डेयरी, अनुभव साल, पढ़ाई 8वीं 10वीं 12वीं, सर्टिफिकेट, ट्रेनिंग, लोन, सरकारी योजना।",
                "mr": "नमस्कार, माझे नाव, काम, दुकान, शेती, दुग्धव्यवसाय, गाई, अनुभव वर्षे, शिक्षण, प्रमाणपत्र, प्रशिक्षण, कर्ज, सरकारी योजना.",
                "ta": "வணக்கம், என் பெயர், வேலை, கடை, விவசாயம், தையல், மின்சாரம், அனுபவம், படிப்பு, சான்றிதழ், பயிற்சி, கடன்.",
                "te": "నమస్కారం, నా పేరు, పని, దుకాణం, వ్యవసాయం, టైలరింగ్, ఎలక్ట్రీషియన్, అనుభవం, చదువు, సర్టిఫికెట్, శిక్షణ, లోన్.",
                "bn": "নমস্কার, আমার নাম, কাজ, দোকান, চাষ, সেলাই, ইলেকট্রিশিয়ান, অভিজ্ঞতা, পড়াশোনা, সার্টিফিকেট, ট্রেনিং, লোন।",
                "en": "Hello, my name, work, general store, kirana shop, farming, tailoring, electrician, plumber, mechanic, years experience, 10th 12th pass, certificate, training, loan.",
            }
            resp = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": (f"audio.{ext}", audio_bytes, mime_type)},
                data={
                    "model": "whisper-large-v3",
                    "language": iso_lang,
                    "temperature": "0",
                    "prompt": whisper_prompts.get(iso_lang, whisper_prompts["hi"]),
                    "response_format": "json",
                },
                timeout=30,
            )
            resp.raise_for_status()
            text = (resp.json().get("text") or "").strip()
            hallucinations = {"झाल", "झाला", "thank you.", "thank you", "thanks for watching.", "you"}
            if text.lower() in hallucinations:
                return {
                    "ok": False,
                    "text": "",
                    "engine": "groq-whisper-large-v3-turbo",
                    "message": "Mic audio sounded silent or unclear (Whisper heard noise). Check your Windows mic input/volume and speak clearly for 2–5 seconds.",
                }
            return {
                "ok": bool(text),
                "text": text,
                "engine": "groq-whisper-large-v3-turbo",
                "message": "" if text else "No speech detected in audio clip.",
            }
        except Exception as exc:
            return {"ok": False, "text": "", "engine": "groq-error", "message": str(exc)}

    if not os.getenv("GEMINI_API_KEY"):
        return {
            "ok": False,
            "text": "",
            "engine": "browser-web-speech",
            "message": "Server-side audio transcription requires GROQ_API_KEY or GEMINI_API_KEY; use the live browser microphone or type/select a demo scenario.",
        }
    try:
        import base64
        from google import genai

        client = genai.Client()
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        resp = client.interactions.create(
            model="gemini-3.5-transcribe",
            input=[
                {"type": "text", "text": f"Transcribe this spoken Indian language audio ({lang}) verbatim."},
                {"type": "audio", "data": b64, "mime_type": mime_type},
            ],
        )
        return {
            "ok": True,
            "text": (resp.output_text or "").strip(),
            "engine": "gemini-3.5-transcribe",
        }
    except Exception as exc:
        return {"ok": False, "text": "", "engine": "error", "message": str(exc)}
