"""Multilingual free-text to structured NSQF skill category mapper."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

from app.data.nsqf_categories import NSQF_CATEGORIES, NSQFCategory


@dataclass
class MappedSkill:
    category_id: str
    code: str
    name: str
    name_hi: str
    sector: str
    nsqf_level: int
    confidence: float
    matched_evidence: list[str]
    source: str = "multilingual-lexical"

    def to_dict(self) -> dict:
        return {
            "category_id": self.category_id,
            "code": self.code,
            "name": self.name,
            "name_hi": self.name_hi,
            "sector": self.sector,
            "nsqf_level": self.nsqf_level,
            "confidence": round(self.confidence, 3),
            "confidence_pct": int(round(self.confidence * 100)),
            "matched_evidence": self.matched_evidence,
            "source": self.source,
        }


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().strip()
    # Keep Unicode letters/digits/spaces so Devanagari/Tamil/Telugu/Bengali are preserved
    text = re.sub(r"[^\w\s\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _keyword_matches(normalized_text: str, tokens: set[str], keyword: str) -> bool:
    kw = _normalize(keyword)
    if not kw:
        return False
    if " " in kw:
        return kw in normalized_text
    if kw in tokens:
        return True
    # Substring check for agglutinative/inflected Indian language words (avoid short ASCII false positives like 'pass' in 'passbook')
    if len(kw) >= 3:
        for tok in tokens:
            is_indic = any(ord(ch) > 127 for ch in tok)
            if kw in tok or ((is_indic or len(tok) >= 6) and tok in kw):
                return True
    return False


def map_text_to_nsqf(text: str, top_k: int = 3) -> list[MappedSkill]:
    """Map free-text multilingual worker description to top-k NSQF categories."""
    norm = _normalize(text)
    if not norm:
        return []

    tokens = set(norm.split())
    scored: list[tuple[float, NSQFCategory, list[str]]] = []

    for cat in NSQF_CATEGORIES:
        evidence: list[str] = []
        raw_score = 0.0

        for kw in cat["keywords"]:
            if _keyword_matches(norm, tokens, kw):
                # Multi-word phrases and non-ASCII native script matches get higher weight
                weight = 1.6 if " " in kw else 1.15
                if any(ord(ch) > 127 for ch in kw):
                    weight += 0.25
                raw_score += weight
                if kw not in evidence:
                    evidence.append(kw)

        for tool in cat["typical_tools"]:
            if _keyword_matches(norm, tokens, tool):
                raw_score += 0.9
                if tool not in evidence:
                    evidence.append(tool)

        # Light boost for words in category name/sector
        name_tokens = set(_normalize(cat["name"]).split())
        overlap = tokens.intersection(name_tokens) - {"and", "the", "for", "of", "in", "work", "worker"}
        for tok in overlap:
            if len(tok) >= 4:
                raw_score += 0.6
                if tok not in evidence:
                    evidence.append(tok)

        if raw_score > 0:
            # Sigmoid-like saturation into [0.35, 0.98]
            confidence = min(0.98, 0.35 + 0.63 * (1.0 - (1.0 / (1.0 + 0.48 * raw_score))))
            scored.append((confidence, cat, evidence[:6]))

    scored.sort(key=lambda item: item[0], reverse=True)

    results = [
        MappedSkill(
            category_id=cat["id"],
            code=cat["code"],
            name=cat["name"],
            name_hi=cat["name_hi"],
            sector=cat["sector"],
            nsqf_level=cat["nsqf_level"],
            confidence=conf,
            matched_evidence=ev,
            source="multilingual-lexical",
        )
        for conf, cat, ev in scored[:top_k]
    ]

    # Optional Groq or Gemini semantic boost when lexical match is missing or low-confidence
    if not results or results[0].confidence < 0.65:
        if os.getenv("GROQ_API_KEY"):
            groq_mapped = _try_groq_map(text, top_k=top_k)
            if groq_mapped:
                return groq_mapped
        if os.getenv("GEMINI_API_KEY"):
            gemini_mapped = _try_gemini_map(text, top_k=top_k)
            if gemini_mapped:
                return gemini_mapped

    return results


def _try_groq_map(text: str, top_k: int = 3) -> list[MappedSkill]:
    """Semantic classification using Groq (openai/gpt-oss-20b) when GROQ_API_KEY is set."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return []
    try:
        import json
        import requests

        cat_summary = "\n".join(
            f"- {c['id']}: {c['name']} ({c['sector']}, NSQF {c['nsqf_level']})"
            for c in NSQF_CATEGORIES
        )
        prompt = (
            "Map the following worker's spoken/written description (in any Indian language, possibly with minor ASR typos) "
            f"to the top {top_k} matching NSQF category IDs from the list below.\n"
            "CRITICAL RULE: If the text ONLY contains a greeting, name, education, or filler (e.g. 'Mera naam Madhur hai', 'Namaste', 'Hello', '12th pass') "
            "and does NOT mention any actual job, trade, shop, farming, craft, or work, you MUST return an empty JSON array: [].\n\n"
            f"Worker text: {text}\n\n"
            f"Categories:\n{cat_summary}\n\n"
            'Return ONLY valid JSON array (or [] if no occupation/work mentioned): [{"category_id": "...", "confidence": 0.85, "evidence": ["1-2 word keyword"]}]. '
            "Each evidence item MUST be a short 1-3 word tool or skill keyword (under 25 chars), NEVER a full sentence."
        )
        for attempt in range(2):
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": prompt}],
                    "reasoning_effort": "low",
                    "temperature": 0.1,
                    "max_tokens": 1024,
                },
                timeout=12,
            )
            if resp.status_code == 429 and attempt == 0:
                import time
                time.sleep(2.0)
                continue
            break
        resp.raise_for_status()
        raw = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end <= start:
            return []
        parsed = json.loads(raw[start:end])
        cat_by_id = {c["id"]: c for c in NSQF_CATEGORIES}
        out: list[MappedSkill] = []
        for item in parsed[:top_k]:
            if isinstance(item, str):
                cid = item.strip()
                conf = 0.82
                ev_raw = []
            elif isinstance(item, dict):
                cid = item.get("category_id")
                conf = float(item.get("confidence", 0.80))
                ev_raw = item.get("evidence") or []
            else:
                continue
            if cid in cat_by_id and conf >= 0.45:
                c = cat_by_id[cid]
                short_ev = [str(e).strip() for e in ev_raw if len(str(e).strip()) <= 28][:4]
                if not short_ev:
                    short_ev = list(c.get("typical_tools", []))[:3]
                out.append(
                    MappedSkill(
                        category_id=c["id"],
                        code=c["code"],
                        name=c["name"],
                        name_hi=c["name_hi"],
                        sector=c["sector"],
                        nsqf_level=c["nsqf_level"],
                        confidence=conf,
                        matched_evidence=short_ev,
                        source="groq-gpt-oss-20b",
                    )
                )
        return out
    except Exception:
        return []


def _try_gemini_map(text: str, top_k: int = 3) -> list[MappedSkill]:
    """Optional semantic classification using Gemini 4 Hydrogen when GEMINI_API_KEY is set."""
    try:
        from google import genai
        import json

        client = genai.Client()
        cat_summary = "\n".join(
            f"- {c['id']}: {c['name']} ({c['sector']}, NSQF {c['nsqf_level']})"
            for c in NSQF_CATEGORIES
        )
        prompt = (
            "Map the following worker's spoken/written description (in any Indian language or English) "
            f"to the top {top_k} matching NSQF category IDs from the list below.\n\n"
            f"Worker text: {text}\n\n"
            f"Categories:\n{cat_summary}\n\n"
            'Return ONLY valid JSON: [{"category_id": "...", "confidence": 0.85, "evidence": ["..."]}]'
        )
        resp = client.interactions.create(model="gemini-4-hydrogen", input=prompt)
        raw = (resp.output_text or "").strip()
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end <= start:
            return []
        parsed = json.loads(raw[start:end])
        cat_by_id = {c["id"]: c for c in NSQF_CATEGORIES}
        out: list[MappedSkill] = []
        for item in parsed[:top_k]:
            cid = item.get("category_id")
            conf = float(item.get("confidence", 0.80))
            if cid in cat_by_id and conf >= 0.45:
                c = cat_by_id[cid]
                out.append(
                    MappedSkill(
                        category_id=c["id"],
                        code=c["code"],
                        name=c["name"],
                        name_hi=c["name_hi"],
                        sector=c["sector"],
                        nsqf_level=c["nsqf_level"],
                        confidence=float(item.get("confidence", 0.78)),
                        matched_evidence=list(item.get("evidence", []))[:5],
                        source="gemini-4-hydrogen",
                    )
                )
        return out
    except Exception:
        return []
