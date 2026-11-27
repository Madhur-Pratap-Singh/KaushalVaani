"""Autonomous Tool-Calling Agentic RAG loop using Groq + HybridRAGStore."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests

from app.data.skilling_programs import SKILLING_PROGRAMS
from app.services.rag_store import RAG_STORE
from app.services.recommender import check_program_eligibility
from app.services.skill_mapper import map_text_to_nsqf

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the KaushalVaani hybrid vector RAG knowledge base of 26 NSQF skill categories, "
                "18 Indian government skilling schemes (DDU-GKY, PMKVY, RSETI, PM Vishwakarma, NRLM, PM-FME, Surya Mitra, etc.), "
                "application steps, and eligibility FAQs. Use this whenever the user asks about any scheme, documents, or skilling option."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query in English, Hindi, or regional language (e.g. 'DDU-GKY ग्रामीण कौशल्या योजना' or 'kirana store loan RSETI').",
                    },
                    "doc_type": {
                        "type": "string",
                        "enum": ["nsqf", "scheme_overview", "scheme_apply", "faq"],
                        "description": "Optional filter by document type.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve (default 4, max 6).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_scheme_eligibility",
            "description": (
                "Check exact eligibility, benefits, official apply URL, and step-by-step form instructions "
                "for a specific skilling program ID against the current worker's profile."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "program_id": {
                        "type": "string",
                        "description": (
                            "Program ID, e.g. 'ddu_gky', 'pmkvy_rpl', 'rseti_self_employment', "
                            "'pm_vishwakarma', 'nrlm_lakhpati_didi', 'pm_fme_food_shg', 'surya_mitra_nise', 'kvk_agri_modernization'."
                        ),
                    },
                },
                "required": ["program_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recommended_programs",
            "description": "Get the worker's currently ranked top government skilling program recommendations based on their NSQF skills and profile.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_k": {"type": "integer", "description": "Number of recommendations to return (default 4)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "map_worker_skills",
            "description": "Map a free-text occupation or work description to structured NSQF skill categories and codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "occupation_text": {"type": "string", "description": "Description of the worker's job, tools, or trade."}
                },
                "required": ["occupation_text"],
            },
        },
    },
]


def _execute_tool(name: str, args: dict[str, Any], sess: Any) -> dict[str, Any]:
    if name == "search_knowledge_base":
        query = str(args.get("query", "")).strip()
        doc_type = args.get("doc_type")
        top_k = min(3, max(1, int(args.get("top_k", 3) or 3)))
        hits = RAG_STORE.retrieve(query, doc_type=doc_type, top_k=top_k)
        compact_hits = [
            {
                "chunk_id": h["chunk_id"],
                "title": h["title"],
                "score": h["score"],
                "text": h["text"][:450],
            }
            for h in hits
        ]
        return {"query": query, "hits_count": len(compact_hits), "chunks": compact_hits}

    if name == "check_scheme_eligibility":
        pid = str(args.get("program_id", "")).strip()
        prog = next((p for p in SKILLING_PROGRAMS if p["id"] == pid), None)
        if not prog:
            # Fallback to RAG search if ID was approximate
            hits = RAG_STORE.retrieve(pid, doc_type="scheme_apply", top_k=2)
            return {"error": f"Unknown program_id '{pid}'", "closest_rag_matches": hits}
        status, note_en, note_hi = check_program_eligibility(
            prog,
            sess.profile.get("experience_years"),
            sess.profile.get("education_level") or "",
        )
        is_hi = sess.lang.startswith("hi")
        return {
            "program_id": prog["id"],
            "name": prog["name"],
            "ministry": prog["ministry_or_scheme"],
            "eligibility_status": status,
            "eligibility_note": note_hi if is_hi else note_en,
            "education_min": prog["education_min"],
            "duration": prog["duration"],
            "stipend_or_support": prog["stipend_or_support"],
            "summary": prog["summary_hi"] if is_hi else prog["summary_en"],
            "apply_url": prog.get("apply_url", "https://www.skillindiadigital.gov.in/"),
            "apply_steps": prog.get("apply_steps_hi" if is_hi else "apply_steps_en", ""),
        }

    if name == "get_recommended_programs":
        top_k = min(6, max(1, int(args.get("top_k", 4) or 4)))
        recs = sess.recommendations[:top_k]
        return {"count": len(recs), "recommendations": recs}

    if name == "map_worker_skills":
        occ = str(args.get("occupation_text", "")).strip()
        mapped = map_text_to_nsqf(occ, top_k=3)
        return {"skills": [m.to_dict() for m in mapped]}

    return {"error": f"Unknown tool: {name}"}


def _post_groq_with_retry(api_key: str, payload: dict[str, Any]) -> requests.Response:
    for attempt in range(2):
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=20,
        )
        if resp.status_code == 429 and attempt == 0:
            time.sleep(2.5)
            continue
        return resp
    return resp


def run_agentic_rag_turn(
    sess: Any,
    next_slot: str,
    max_steps: int = 4,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run an autonomous tool-calling Agentic RAG turn via Groq.

    Returns (reply_text, trace). Returns (None, trace) if Groq is unavailable or fails.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None, []

    trace: list[dict[str, Any]] = []
    top_skill = sess.mapped_skills[0]["name"] if sess.mapped_skills else "Unknown yet"

    slot_instruction = {
        "occupation": (
            "The worker has NOT told you their occupation/job yet. "
            "Greet them warmly (by name if given) and ask ONLY what work or occupation they currently do. "
            "NEVER ask about years of experience, education, or goal."
        ),
        "experience": "Acknowledge their occupation and ask ONLY how many years of experience they have.",
        "education": "Ask ONLY about their education/schooling level (e.g., 5th, 8th, 10th, 12th, or no formal schooling) to check eligibility.",
        "goal": "Ask ONLY what their goal is (government certificate/RPL, new skill training, job placement, or loan/toolkit for own business).",
        "complete": (
            "Answer the user's latest question directly and helpfully! "
            "If they ask about ANY specific scheme (e.g. DDU-GKY, PMKVY, RSETI, PM Vishwakarma), call `search_knowledge_base` "
            "and/or `check_scheme_eligibility` first, then explain what that scheme is, whether they are eligible, its benefits, and its official apply URL. "
            "Do NOT repeat their profile summary unless relevant. "
            "Only if they haven't asked a specific question, call `get_recommended_programs` and briefly summarize their top match."
        ),
    }.get(next_slot, "Respond naturally.")

    system_prompt = (
        f"You are KaushalVaani, an Agentic RAG skilling counselor for rural Indian workers speaking in {sess.lang}.\n"
        "You have tools to search the NSQF & Government Skilling Schemes vector knowledge base (`search_knowledge_base`), "
        "check eligibility (`check_scheme_eligibility`), get ranked recommendations (`get_recommended_programs`), "
        "and map skills (`map_worker_skills`).\n"
        "Always ground scheme facts, eligibility rules, and apply URLs in tool outputs—never invent URLs.\n"
        "Keep replies concise (2-4 short sentences), warm, and easy for a rural worker to understand.\n\n"
        f"Current Worker Profile: {json.dumps(sess.profile, ensure_ascii=False)}\n"
        f"Top Mapped NSQF Skill: {top_skill}\n"
        f"STRICT NEXT STEP ({next_slot}): {slot_instruction}"
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in sess.messages[-6:]:
        messages.append({"role": m["role"], "content": m["text"]})

    try:
        for step in range(max_steps):
            payload: dict[str, Any] = {
                "model": "openai/gpt-oss-20b",
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "tool_choice": "auto",
                "reasoning_effort": "low",
                "temperature": 0.3,
                "max_tokens": 2048,
            }
            resp = _post_groq_with_retry(api_key, payload)
            resp.raise_for_status()
            choice_msg = resp.json()["choices"][0]["message"]
            tool_calls = choice_msg.get("tool_calls") or []

            if not tool_calls:
                content = (choice_msg.get("content") or "").strip()
                return (content or None), trace

            # Append assistant tool-call message
            messages.append(
                {
                    "role": "assistant",
                    "content": choice_msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                result = _execute_tool(fn_name, parsed_args, sess)
                trace.append(
                    {
                        "step": step + 1,
                        "tool": fn_name,
                        "args": parsed_args,
                        "chunk_ids": [c["chunk_id"] for c in result.get("chunks", [])] if "chunks" in result else [],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # Final synthesis call if max_steps exhausted on tool calls
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "openai/gpt-oss-20b",
                "messages": messages,
                "reasoning_effort": "low",
                "temperature": 0.3,
                "max_tokens": 2048,
            },
            timeout=20,
        )
        resp.raise_for_status()
        content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        return (content or None), trace
    except Exception:
        return None, trace
