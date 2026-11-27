"""Automated evaluation benchmark for skill mapping & skilling recommendations.

Measures:
- Top-1 and Top-3 NSQF Skill-Category Mapping Accuracy
- Recommendation Relevance (expected program in Top-3)
- Profile Slot Extraction (experience years)
- End-to-end latency
"""

from __future__ import annotations

import time
from typing import Any

from app.services.conversation import create_session, process_turn
from app.services.recommender import recommend_programs
from app.services.skill_mapper import map_text_to_nsqf

EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "hi_electrician_rpl",
        "lang": "hi-IN",
        "text": "मैं 4 साल से गांव में घरों की बिजली वायरिंग, स्विच बोर्ड और पंखा लगाने का काम करता हूँ। मुझे सरकारी सर्टिफिकेट चाहिए।",
        "expected_nsqf": "elec_domestic_wireman",
        "expected_program": "pmkvy_rpl",
        "expected_exp": 4,
    },
    {
        "id": "hi_tailor_shg",
        "lang": "hi-IN",
        "text": "मैं घर पर सिलाई मशीन से ब्लाउज और सूट सिलती हूँ, 3 साल का अनुभव है। पढ़ी-लिखी नहीं हूँ, अपना काम बढ़ाने के लिए लोन चाहिए।",
        "expected_nsqf": "apparel_tailoring_sewing",
        "expected_program": "pm_vishwakarma",
        "expected_exp": 3,
    },
    {
        "id": "ta_mason_rpl",
        "lang": "ta-IN",
        "text": "நான் 5 வருடமாக கட்டிட வேலை, சிமெண்ட் பூச்சு மற்றும் டைல்ஸ் ஒட்டும் வேலை செய்கிறேன்.",
        "expected_nsqf": "const_masonry_tiling",
        "expected_program": "pmkvy_rpl",
        "expected_exp": 5,
    },
    {
        "id": "mr_dairy_farmer",
        "lang": "mr-IN",
        "text": "मी दुग्धव्यवसाय करतो, माझ्याकडे गाई आणि म्हशी आहेत, मला डेअरी लोन हवे आहे.",
        "expected_nsqf": "agri_dairy_livestock",
        "expected_program": "rseti_self_employment",
        "expected_exp": None,
    },
    {
        "id": "en_solar_tech",
        "lang": "en-IN",
        "text": "I want to learn solar panel and solar pump installation and maintenance.",
        "expected_nsqf": "green_solar_technician",
        "expected_program": "surya_mitra_nise",
        "expected_exp": None,
    },
    {
        "id": "hinglish_mechanic",
        "lang": "en-IN",
        "text": "Main 2 saal se bike aur scooter repairing, puncture aur servicing ka kaam garage me karta hu.",
        "expected_nsqf": "auto_two_wheeler_repair",
        "expected_program": "pmkvy_rpl",
        "expected_exp": 2,
    },
    {
        "id": "hi_plumber",
        "lang": "hi-IN",
        "text": "मैं नल, पाइप फिटिंग और पानी की टंकी लगाने का काम सीखना चाहता हूँ।",
        "expected_nsqf": "const_plumbing_sanitation",
        "expected_program": "pmkvy_construction_plumbing",
        "expected_exp": None,
    },
    {
        "id": "hi_food_shg",
        "lang": "hi-IN",
        "text": "हमारी महिलाएं घर पर अचार, पापड़ और मसाला पैकिंग का काम करती हैं, मशीन के लिए सब्सिडी चाहिए।",
        "expected_nsqf": "food_processing_preservation",
        "expected_program": "pm_fme_food_shg",
        "expected_exp": None,
    },
    {
        "id": "bn_farming",
        "lang": "bn-IN",
        "text": "আমি গ্রামে ধান চাষ এবং সবজি কৃষি কাজ করি।",
        "expected_nsqf": "agri_crop_cultivation",
        "expected_program": "kvk_agri_modernization",
        "expected_exp": None,
    },
    {
        "id": "hi_csc_digital",
        "lang": "hi-IN",
        "text": "मैंने 12वीं पास की है, मैं कंप्यूटर, डेटा एंट्री और ऑनलाइन फॉर्म भरने का काम सीखकर नौकरी करना चाहता हूँ।",
        "expected_nsqf": "it_digital_csc_operator",
        "expected_program": "pmkvy_digital_csc",
        "expected_exp": None,
    },
]


def run_evaluation() -> dict[str, Any]:
    t0 = time.perf_counter()
    top1_hits = 0
    top3_hits = 0
    rec_hits = 0
    exp_checks = 0
    exp_hits = 0
    details: list[dict[str, Any]] = []

    for case in EVAL_CASES:
        sess = create_session(case["lang"])
        sess = process_turn(sess.session_id, case["text"], case["lang"])

        mapped_ids = [s["category_id"] for s in sess.mapped_skills]
        rec_ids = [r["id"] for r in sess.recommendations]

        is_top1 = bool(mapped_ids and mapped_ids[0] == case["expected_nsqf"])
        is_top3 = case["expected_nsqf"] in mapped_ids[:3]
        is_rec = case["expected_program"] in rec_ids[:3]

        if is_top1:
            top1_hits += 1
        if is_top3:
            top3_hits += 1
        if is_rec:
            rec_hits += 1

        if case["expected_exp"] is not None:
            exp_checks += 1
            if sess.profile.get("experience_years") == case["expected_exp"]:
                exp_hits += 1

        details.append(
            {
                "id": case["id"],
                "lang": case["lang"],
                "expected_nsqf": case["expected_nsqf"],
                "predicted_top1": mapped_ids[0] if mapped_ids else None,
                "top1_match": is_top1,
                "top3_match": is_top3,
                "expected_program": case["expected_program"],
                "predicted_programs": rec_ids[:3],
                "rec_in_top3": is_rec,
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    total = len(EVAL_CASES)
    return {
        "total_cases": total,
        "top1_skill_accuracy": round(top1_hits / total, 3),
        "top3_skill_accuracy": round(top3_hits / total, 3),
        "recommendation_top3_relevance": round(rec_hits / total, 3),
        "experience_slot_accuracy": round(exp_hits / exp_checks, 3) if exp_checks else 1.0,
        "latency_ms": elapsed_ms,
        "details": details,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_evaluation(), indent=2, ensure_ascii=False))
