"""Hybrid Vector RAG Knowledge Base over NSQF categories, skilling schemes, and FAQ docs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.data.nsqf_categories import NSQF_CATEGORIES
from app.data.skilling_programs import SKILLING_PROGRAMS


@dataclass
class KnowledgeChunk:
    chunk_id: str
    doc_type: str  # "nsqf" | "scheme_overview" | "scheme_apply" | "faq"
    source_id: str
    title: str
    text: str

    def to_dict(self, score: float = 0.0) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_type": self.doc_type,
            "source_id": self.source_id,
            "title": self.title,
            "score": round(float(score), 4),
            "text": self.text,
        }


class HybridRAGStore:
    """Dual-space TF-IDF (word + multilingual char_wb) vector store for Indian skilling docs."""

    def __init__(self) -> None:
        self.chunks: list[KnowledgeChunk] = []
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
        self._word_matrix = None
        self._char_matrix = None
        self._build_index()

    def _build_index(self) -> None:
        chunks: list[KnowledgeChunk] = []

        # 1. Index all 26 NSQF Categories
        for cat in NSQF_CATEGORIES:
            kws = ", ".join(cat["keywords"][:18])
            tools = ", ".join(cat["typical_tools"])
            text = (
                f"NSQF Category: {cat['name']} ({cat['name_hi']})\n"
                f"Code: {cat['code']} | Sector: {cat['sector']} | NSQF Level: {cat['nsqf_level']}\n"
                f"Typical Tools/Tasks: {tools}\n"
                f"Multilingual Keywords: {kws}"
            )
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"nsqf:{cat['id']}",
                    doc_type="nsqf",
                    source_id=cat["id"],
                    title=f"{cat['name']} ({cat['code']})",
                    text=text,
                )
            )

        # 2. Index all 18 Government Skilling Programs (chunked into Overview + Apply/Eligibility)
        for prog in SKILLING_PROGRAMS:
            benefits = "; ".join(prog["benefits"])
            overview_text = (
                f"Scheme: {prog['name']} (Short Name: {prog['short_name']})\n"
                f"Ministry: {prog['ministry_or_scheme']} | Type: {prog['program_type']}\n"
                f"Duration: {prog['duration']} | Support/Stipend: {prog['stipend_or_support']}\n"
                f"Mode: {prog['mode']}\n"
                f"Summary (EN): {prog['summary_en']}\n"
                f"Summary (HI): {prog['summary_hi']}\n"
                f"Key Benefits: {benefits}"
            )
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"scheme:{prog['id']}:overview",
                    doc_type="scheme_overview",
                    source_id=prog["id"],
                    title=f"{prog['name']} — Overview & Benefits",
                    text=overview_text,
                )
            )

            apply_text = (
                f"Scheme Application & Eligibility: {prog['name']} ({prog['short_name']})\n"
                f"Minimum Education: {prog['education_min']}\n"
                f"Experience Required: {prog['min_experience_years']}+ years\n"
                f"Official Apply URL: {prog.get('apply_url', 'https://www.skillindiadigital.gov.in/')}\n"
                f"Steps (EN): {prog.get('apply_steps_en', '')}\n"
                f"Steps (HI): {prog.get('apply_steps_hi', '')}"
            )
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"scheme:{prog['id']}:apply",
                    doc_type="scheme_apply",
                    source_id=prog["id"],
                    title=f"{prog['name']} — Eligibility & How to Apply",
                    text=apply_text,
                )
            )

        # 3. Index Markdown/Text files in app/data/knowledge_base/
        kb_dir = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"
        if kb_dir.exists():
            for path in sorted(kb_dir.glob("*.md")) + sorted(kb_dir.glob("*.txt")):
                content = path.read_text(encoding="utf-8", errors="ignore").strip()
                sections = [s.strip() for s in content.split("\n## ") if s.strip()]
                for idx, sec in enumerate(sections):
                    sec_text = sec if sec.startswith("#") else f"## {sec}"
                    first_line = sec_text.splitlines()[0].lstrip("# ").strip()
                    chunks.append(
                        KnowledgeChunk(
                            chunk_id=f"faq:{path.stem}:{idx}",
                            doc_type="faq",
                            source_id=path.stem,
                            title=first_line[:80],
                            text=sec_text,
                        )
                    )

        self.chunks = chunks
        corpus = [c.text for c in chunks]
        self._word_matrix = self._word_vec.fit_transform(corpus)
        self._char_matrix = self._char_vec.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        doc_type: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks using hybrid word + multilingual char n-gram cosine similarity."""
        q = (query or "").strip()
        if not q or not self.chunks:
            return []

        q_word = self._word_vec.transform([q])
        q_char = self._char_vec.transform([q])

        word_scores = cosine_similarity(q_word, self._word_matrix)[0]
        char_scores = cosine_similarity(q_char, self._char_matrix)[0]
        combined = 0.45 * word_scores + 0.55 * char_scores

        indices = np.argsort(combined)[::-1]
        results: list[dict[str, Any]] = []
        for idx in indices:
            chunk = self.chunks[int(idx)]
            if doc_type and chunk.doc_type != doc_type:
                continue
            score = float(combined[int(idx)])
            if score <= 0.01 and len(results) >= 1:
                break
            results.append(chunk.to_dict(score=score))
            if len(results) >= top_k:
                break
        return results


RAG_STORE = HybridRAGStore()
