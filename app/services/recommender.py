"""Skilling program recommendation engine with explainable reasoning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.data.skilling_programs import SKILLING_PROGRAMS, SkillingProgram
from app.services.skill_mapper import MappedSkill


@dataclass
class ProgramRecommendation:
    program: SkillingProgram
    match_score: float
    reasons_en: list[str]
    reasons_hi: list[str]
    matched_skills: list[str]
    eligibility_status: str = "Eligible"
    eligibility_note_en: str = ""
    eligibility_note_hi: str = ""

    def to_dict(self, lang: str = "hi-IN") -> dict[str, Any]:
        is_hi = lang.startswith("hi") or lang == "hinglish"
        return {
            "id": self.program["id"],
            "name": self.program["name"],
            "short_name": self.program["short_name"],
            "ministry_or_scheme": self.program["ministry_or_scheme"],
            "program_type": self.program["program_type"],
            "duration": self.program["duration"],
            "stipend_or_support": self.program["stipend_or_support"],
            "mode": self.program["mode"],
            "education_min": self.program["education_min"],
            "benefits": self.program["benefits"],
            "apply_url": self.program.get("apply_url", "https://www.skillindiadigital.gov.in/"),
            "apply_steps": self.program.get("apply_steps_hi" if is_hi else "apply_steps_en", ""),
            "apply_steps_en": self.program.get("apply_steps_en", ""),
            "apply_steps_hi": self.program.get("apply_steps_hi", ""),
            "eligibility_status": self.eligibility_status,
            "eligibility_note": self.eligibility_note_hi if is_hi else self.eligibility_note_en,
            "summary": self.program["summary_hi"] if is_hi else self.program["summary_en"],
            "summary_en": self.program["summary_en"],
            "summary_hi": self.program["summary_hi"],
            "match_score": round(self.match_score, 3),
            "match_pct": min(99, max(45, int(round(self.match_score * 100)))),
            "matched_skills": self.matched_skills,
            "reasons": self.reasons_hi if is_hi else self.reasons_en,
            "reasons_en": self.reasons_en,
            "reasons_hi": self.reasons_hi,
        }


def check_program_eligibility(
    prog: SkillingProgram,
    exp_years: int | None,
    education: str = "",
) -> tuple[str, str, str]:
    """Return (eligibility_status, note_en, note_hi) for a program and worker profile."""
    edu_lower = (education or "").lower()
    elig_status = "Eligible"
    elig_en = f"Meets criteria ({prog['education_min']})."
    elig_hi = f"आप पात्र हैं ({prog['education_min']})।"
    if exp_years is not None and exp_years < prog["min_experience_years"]:
        elig_status = "Needs More Experience"
        elig_en = f"Requires {prog['min_experience_years']}+ years experience (you have {exp_years})."
        elig_hi = f"इसके लिए कम से कम {prog['min_experience_years']} साल का अनुभव चाहिए (आपका {exp_years} साल है)।"
    elif prog["id"] == "ddu_gky" and any(k in edu_lower for k in ("12th", "10th", "8th", "5th")):
        elig_en = "Eligible if rural resident aged 15–35 years."
        elig_hi = "यदि आपकी उम्र 15–35 वर्ष है और आप ग्रामीण क्षेत्र से हैं, तो आप पात्र हैं।"
    return elig_status, elig_en, elig_hi


def recommend_programs(
    mapped_skills: list[MappedSkill],
    profile: dict[str, Any],
    top_k: int = 4,
) -> list[ProgramRecommendation]:
    """Rank skilling programs based on mapped NSQF skills and worker profile."""
    if not mapped_skills:
        return []

    skill_conf = {s.category_id: s.confidence for s in mapped_skills}
    skill_name = {s.category_id: s.name for s in mapped_skills}
    exp_years = profile.get("experience_years")
    goal = (profile.get("goal") or "").lower()
    education = (profile.get("education_level") or "").lower()

    recs: list[ProgramRecommendation] = []

    for prog in SKILLING_PROGRAMS:
        overlap_ids = [cid for cid in prog["target_nsqf_ids"] if cid in skill_conf]
        if not overlap_ids:
            continue

        # Base score from strongest overlapping NSQF skill
        best_skill_score = max(skill_conf[cid] for cid in overlap_ids)
        score = 0.55 * best_skill_score + 0.10 * min(len(overlap_ids) - 1, 2)

        reasons_en: list[str] = []
        reasons_hi: list[str] = []
        matched_names = [skill_name[cid] for cid in overlap_ids]

        reasons_en.append(f"Directly matches your mapped skill: {matched_names[0]}.")
        reasons_hi.append(f"यह आपके कौशल ({matched_names[0]}) से सीधे मेल खाता है।")

        # Experience alignment
        if exp_years is not None:
            min_exp = prog["min_experience_years"]
            max_exp = prog["max_experience_years"]
            if exp_years >= 2 and prog["program_type"] == "RPL (Certification)":
                score += 0.24
                reasons_en.append(
                    f"With {exp_years} years of hands-on work, RPL lets you get an official NSQF certificate without long classes."
                )
                reasons_hi.append(
                    f"आपके {exp_years} साल के अनुभव के कारण RPL से बिना लंबी क्लास किए सीधे सरकारी सर्टिफिकेट मिल सकता है।"
                )
            elif exp_years >= min_exp and (max_exp is None or exp_years <= max_exp):
                score += 0.10
                if prog["id"] == "pm_vishwakarma":
                    score += 0.10
                    reasons_en.append("Experienced artisans qualify for ₹500/day stipend, ₹15,000 toolkit & 5% loan.")
                    reasons_hi.append("अनुभवी कारीगरों को ₹500/दिन भत्ता, ₹15,000 टूलकिट और 5% ब्याज पर लोन मिलता है।")
            elif exp_years < min_exp:
                score -= 0.18

        # Goal alignment
        if any(w in goal for w in ["business", "loan", "shop", "own", "vyapar", "dukan", "अपना", "लोन", "व्यापार", "व्यवसाय"]):
            if prog["program_type"] == "Enterprise & Loan":
                score += 0.22
                reasons_en.append("Aligned with your goal of starting or expanding your own work with loan/toolkit support.")
                reasons_hi.append("अपना काम/व्यवसाय शुरू करने और लोन-टूलकिट पाने के आपके लक्ष्य के लिए उपयुक्त।")
        if prog["id"] == "pm_fme_food_shg" and "food_processing_preservation" in overlap_ids:
            score += 0.16
            reasons_en.append("Offers 35% machinery subsidy & FSSAI support specifically for micro food units.")
            reasons_hi.append("खाद्य प्रसंस्करण मशीनों पर 35% सरकारी सब्सिडी और FSSAI सहायता मिलती है।")
        elif any(w in goal for w in ["job", "naukri", "salary", "placement", "नौकरी", "कंपनी", "काम"]):
            if prog["program_type"] in ("Residential Placement", "Short-Term Training"):
                score += 0.16
                reasons_en.append("Includes structured training and job placement assistance.")
                reasons_hi.append("इसमें ट्रेनिंग के साथ नौकरी (प्लेसमेंट) दिलाने में सीधी मदद शामिल है।")
        elif any(w in goal for w in ["certificate", "sarkari", "rpl", "सर्टिफिकेट", "प्रमाणपत्र"]):
            if prog["program_type"] == "RPL (Certification)":
                score += 0.20

        # Education accessibility
        if any(w in education for w in ["no", "none", "illiterate", "5th", "अनपढ़", "पढ़ा नहीं", "पांचवीं", "कम"]):
            if "no formal" in prog["education_min"].lower() or "non-literate" in prog["education_min"].lower():
                score += 0.14
                reasons_en.append("No formal school degree required—accessible via practical & oral instruction.")
                reasons_hi.append("इसमें किसी औपचारिक स्कूली डिग्री की ज़रूरत नहीं है।")

        elig_status, elig_en, elig_hi = check_program_eligibility(prog, exp_years, education)

        recs.append(
            ProgramRecommendation(
                program=prog,
                match_score=min(0.99, max(0.30, score)),
                reasons_en=reasons_en,
                reasons_hi=reasons_hi,
                matched_skills=matched_names,
                eligibility_status=elig_status,
                eligibility_note_en=elig_en,
                eligibility_note_hi=elig_hi,
            )
        )

    recs.sort(key=lambda r: r.match_score, reverse=True)
    return recs[:top_k]
