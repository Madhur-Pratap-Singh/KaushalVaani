"""FastAPI backend for KaushalVaani Voice-Based Livelihood Mapping & Skilling Agent."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.data.nsqf_categories import NSQF_CATEGORIES
from app.data.skilling_programs import SKILLING_PROGRAMS
from app.services.conversation import (
    DEMO_SCENARIOS,
    SUPPORTED_LANGUAGES,
    create_session,
    process_turn,
    transcribe_audio_bytes,
)
from app.services.groq_client import has_groq_key
from app.services.rag_store import RAG_STORE
from app.services.recommender import recommend_programs
from app.services.skill_mapper import map_text_to_nsqf

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="KaushalVaani – Voice-Based Livelihood Mapping & Skilling Agent",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartSessionReq(BaseModel):
    lang: str = "hi-IN"


class TurnReq(BaseModel):
    session_id: str
    text: str
    lang: str | None = None


class MapSkillsReq(BaseModel):
    text: str
    experience_years: int | None = None
    goal: str | None = None
    education_level: str | None = None
    lang: str = "hi-IN"


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "groq_configured": has_groq_key(),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "nsqf_categories_count": len(NSQF_CATEGORIES),
        "programs_count": len(SKILLING_PROGRAMS),
        "rag_chunks_count": len(RAG_STORE.chunks),
        "architecture": "agentic-rag",
    }


@app.get("/api/rag/search")
def api_rag_search(q: str, doc_type: str | None = None, top_k: int = 5) -> dict[str, Any]:
    return {
        "query": q,
        "results": RAG_STORE.retrieve(q, doc_type=doc_type, top_k=min(10, max(1, top_k))),
    }


@app.get("/api/languages")
def get_languages() -> dict[str, Any]:
    return {"languages": SUPPORTED_LANGUAGES}


@app.get("/api/scenarios")
def get_scenarios() -> dict[str, Any]:
    return {"scenarios": DEMO_SCENARIOS}


@app.get("/api/catalog")
def get_catalog() -> dict[str, Any]:
    return {
        "nsqf_categories": NSQF_CATEGORIES,
        "skilling_programs": SKILLING_PROGRAMS,
    }


@app.post("/api/session/start")
def api_start_session(req: StartSessionReq) -> dict[str, Any]:
    sess = create_session(req.lang)
    return {
        "session_id": sess.session_id,
        "lang": sess.lang,
        "stage": sess.stage,
        "messages": sess.messages,
        "profile": sess.profile,
        "mapped_skills": sess.mapped_skills,
        "recommendations": sess.recommendations,
        "agent_trace": sess.agent_trace,
    }


@app.post("/api/session/turn")
def api_session_turn(req: TurnReq) -> dict[str, Any]:
    sess = process_turn(req.session_id, req.text, req.lang)
    return {
        "session_id": sess.session_id,
        "lang": sess.lang,
        "stage": sess.stage,
        "messages": sess.messages,
        "profile": sess.profile,
        "mapped_skills": sess.mapped_skills,
        "recommendations": sess.recommendations,
        "agent_trace": sess.agent_trace,
    }


@app.post("/api/session/audio")
async def api_session_audio(
    audio: UploadFile = File(...),
    session_id: str = Form(""),
    lang: str = Form("hi-IN"),
) -> dict[str, Any]:
    raw = await audio.read()
    res = transcribe_audio_bytes(raw, mime_type=audio.content_type or "audio/webm", lang=lang)
    if not res.get("ok") or not res.get("text"):
        return {"transcription": res, "session": None}
    sess = process_turn(session_id, res["text"], lang)
    return {
        "transcription": res,
        "session": {
            "session_id": sess.session_id,
            "lang": sess.lang,
            "stage": sess.stage,
            "messages": sess.messages,
            "profile": sess.profile,
            "mapped_skills": sess.mapped_skills,
            "recommendations": sess.recommendations,
            "agent_trace": sess.agent_trace,
        },
    }


_TTS_VOICES: dict[str, str] = {
    "hi-IN": "hi-IN-SwaraNeural",
    "mr-IN": "mr-IN-AarohiNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "te-IN": "te-IN-ShrutiNeural",
    "bn-IN": "bn-IN-TanishaaNeural",
    "en-IN": "en-IN-NeerjaNeural",
}


class TtsReq(BaseModel):
    text: str
    lang: str = "hi-IN"


@app.post("/api/tts")
async def api_tts(req: TtsReq) -> Response:
    clean = re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", req.text or "")
    clean = re.sub(r"https?://\S+", "", clean)
    clean = re.sub(r"[*_`#•|]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return Response(status_code=204)

    voice = _TTS_VOICES.get(req.lang, "hi-IN-SwaraNeural")
    try:
        comm = edge_tts.Communicate(clean[:900], voice)
        audio_chunks = bytearray()
        async for msg in comm.stream():
            if msg["type"] == "audio":
                audio_chunks.extend(msg["data"])
        if not audio_chunks:
            return Response(status_code=204)
        return Response(content=bytes(audio_chunks), media_type="audio/mpeg")
    except Exception:
        return Response(status_code=204)


@app.post("/api/map-skills")
def api_map_skills(req: MapSkillsReq) -> dict[str, Any]:
    mapped = map_text_to_nsqf(req.text, top_k=3)
    profile = {
        "experience_years": req.experience_years,
        "goal": req.goal,
        "education_level": req.education_level,
    }
    recs = recommend_programs(mapped, profile, top_k=4)
    return {
        "mapped_skills": [m.to_dict() for m in mapped],
        "recommendations": [r.to_dict(lang=req.lang) for r in recs],
    }


@app.get("/api/evaluate")
def api_evaluate() -> dict[str, Any]:
    from tests.evaluate import run_evaluation

    return run_evaluation()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
