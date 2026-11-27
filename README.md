# 🎙️ KaushalVaani (कौशलवाणी)

> **Voice-Based Livelihood Mapping & Skilling Recommendation Agent**  
> A voice-first Agentic RAG app that helps rural Indian workers discover government skilling programs by speaking in their own language.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

---

## 🌟 Features

| Feature | Detail |
|---|---|
| 🎤 Voice Input | Mic → Groq Whisper STT (Hindi, English, Marathi, Tamil, Telugu, Bengali) |
| 🤖 Agentic RAG | Groq `openai/gpt-oss-20b` tool-calling agent with 4 tools |
| 🗺️ Skill Mapping | Multilingual lexical + LLM fallback → 26 NSQF categories |
| 📋 Recommendations | 18 curated skilling programs matched to worker profile |
| 🔊 TTS | Microsoft Edge Neural voices in 6 Indian languages |
| 🌐 Languages | Hindi, Hinglish, English, Marathi, Tamil, Telugu, Bengali |

---

## 🏗️ Architecture

```
Voice Input (MediaRecorder)
       │
       ▼
Groq Whisper STT  ──► Text
       │
       ▼
Agentic RAG Loop (Groq openai/gpt-oss-20b)
  ├── search_knowledge_base   (TF-IDF hybrid RAG, 65 chunks)
  ├── map_worker_skills        (multilingual lexical + LLM)
  ├── check_scheme_eligibility (rule-based)
  └── get_recommended_programs (scoring engine)
       │
       ▼
FastAPI Backend  ──► JSON response
       │
       ▼
Edge-TTS Neural TTS  ──► Audio playback
```

---

## 🚀 Local Setup

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/kaushalvaani.git
cd kaushalvaani

# Install uv (fast Python package manager)
pip install uv

# Install dependencies
uv sync

# Set environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# Run
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

---

## ⚙️ Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | Groq API key for Whisper STT + LLM |
| `GEMINI_API_KEY` | Optional | Fallback LLM (Gemini) |

Get a free Groq API key at [console.groq.com](https://console.groq.com)

---

## ☁️ Deploy on Render (Free)

1. Fork this repo
2. Go to [render.com](https://render.com) → **New Web Service** → connect your fork
3. Render auto-detects `render.yaml`
4. In **Environment** tab → add `GROQ_API_KEY` secret
5. Click **Deploy** — live in ~3 minutes!

---

## 📁 Project Structure

```
kaushalvaani/
├── app/
│   ├── main.py                    # FastAPI app + TTS + Whisper endpoints
│   ├── data/
│   │   ├── nsqf_categories.py     # 26 NSQF skill categories (multilingual)
│   │   ├── skilling_programs.py   # 18 curated govt programs
│   │   └── knowledge_base/        # RAG knowledge base (Markdown)
│   └── services/
│       ├── agentic_rag.py         # Groq tool-calling agent loop
│       ├── conversation.py        # Multi-turn dialogue manager
│       ├── skill_mapper.py        # Multilingual skill mapper
│       ├── recommender.py         # Program recommendation engine
│       └── rag_store.py           # TF-IDF hybrid vector store
├── static/
│   ├── index.html                 # Single-page UI
│   ├── app.js                     # Frontend logic (mic, TTS, chat)
│   └── styles.css
├── tests/
│   └── evaluate.py                # 10-case multilingual eval suite
├── render.yaml                    # Render deploy config
├── pyproject.toml                 # Python project config (uv)
└── requirements.txt               # Pinned deps
```

---

## 📊 Evaluation Results

| Metric | Score |
|---|---|
| Top-1 Accuracy | 100% |
| Top-3 Accuracy | 100% |
| Recommendation@3 | 100% |
| Avg Latency | ~69ms |

---

## 🛠️ Tech Stack

- **Backend:** FastAPI + Uvicorn
- **LLM:** Groq `openai/gpt-oss-20b` (tool-calling Agentic RAG)
- **STT:** Groq Whisper Large v3
- **TTS:** Microsoft Edge Neural TTS (`edge-tts`)
- **Embeddings:** TF-IDF hybrid (word + multilingual char_wb n-gram)
- **Frontend:** Vanilla JS + Tailwind CSS CDN

---

## 👤 Author

**Madhur Pratap Singh** · [madhurpratapsingh376@gmail.com](mailto:madhurpratapsingh376@gmail.com)
