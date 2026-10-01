<div align="center">

# 🎬 MeetMind — AI Meeting Intelligence Assistant

**Turn any meeting recording or YouTube video into a transcript, summary, and a chatbot you can talk to — powered by Whisper, Sarvam AI, and Mistral.**

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B) ![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C) ![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDB-orange) ![Mistral AI](https://img.shields.io/badge/Mistral-LLM-FA520F) ![Whisper](https://img.shields.io/badge/Whisper-STT-412991)

</div>

---

## 📌 What is this?

Most "chat with your meeting" tools either need a paid SaaS subscription or give you a black-box transcript with no real intelligence behind it.

**AI Meeting Assistant** runs locally, accepts a YouTube link or a local audio/video file, and turns it into a structured, queryable meeting record — a clean human-sounding summary, action items, key decisions, sentiment, formal minutes, and a RAG chatbot grounded strictly in that meeting's content.

Every time you analyse a new meeting, the previous meeting's vector data is **fully wiped before the new one is indexed** — so the chatbot never mixes answers between meetings. No manual cleanup, no stale context.

## 🚀 Features

| Feature | Description |
|---|---|
| 🎙️ **Dual-Engine Transcription** | Local Whisper for English, Sarvam AI for Hinglish (Hindi-English code-switching) |
| 🧠 **Fresh Vector Store Per Meeting** | `vector_db/` is wiped and rebuilt on every run — zero cross-meeting contamination |
| 📋 **Human-Sounding Summaries** | Prompts explicitly tuned to avoid robotic markdown output — reads like a person wrote it |
| ✅ **Action Item Extraction** | Task, owner, and deadline pulled out automatically where mentioned |
| 🔑 **Key Decision Tracking** | What was actually agreed or decided in the meeting |
| 💡 **Sentiment Analysis** | Tone, energy level, and collaboration quality of the meeting |
| 📄 **Formal Meeting Minutes** | Structured, professional document generated on demand |
| 💬 **Grounded RAG Chatbot** | Answers strictly from the current transcript — refuses to answer from outside knowledge |
| 📥 **One-Click PDF Export** | Clean, branded PDF report of the full analysis |
| 🔁 **Live Pipeline Status** | Sidebar shows each processing stage updating in real time, not just at the end |

## 🏗️ Architecture

```
YouTube URL / Local File
          │
          ▼
   utils/audio_processor.py
   ├── Download (yt-dlp) or convert (pydub)
   └── Split into 10-minute chunks
          │
          ▼
   core/transcriber.py
   ├── english   → Whisper (local)
   └── hinglish  → Sarvam AI (cloud, auto-translates to English)
          │
          ▼
   Full transcript
          │
   ┌──────┼─────────────────────────────────┐
   ▼      ▼                                 ▼
core/summarizer.py   core/extractor.py    core/vector_store.py
├── Title              ├── Action items    ├── Wipe vector_db/
└── Summary             ├── Decisions       ├── Chunk transcript
                         ├── Questions       ├── Embed (MiniLM)
                         └── Sentiment       └── Store in ChromaDB
                                                       │
                                                       ▼
                                              core/rag_engine.py
                                              ├── Retrieve top-k chunks
                                              ├── Ground prompt in context
                                              └── Mistral generates answer
                                                       │
                                                       ▼
                                                  Streamlit UI
                                       (app.py) — results, chat, PDF export
```

## 🛠️ Tech Stack

**Core**
- [Streamlit](https://streamlit.io) — web UI
- [LangChain](https://www.langchain.com) (LCEL) — orchestration for every LLM chain
- [Mistral AI](https://mistral.ai) — `mistral-small-latest` for summarisation, extraction, and chat

**Transcription**
- [OpenAI Whisper](https://github.com/openai/whisper) — local English speech-to-text
- [Sarvam AI](https://sarvam.ai) — Hindi/Hinglish speech-to-text-translate API

**RAG Pipeline**
- [ChromaDB](https://www.trychroma.com) — local vector store
- HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`) — embeddings

**Audio & Export**
- yt-dlp, pydub, FFmpeg — audio acquisition and processing
- ReportLab — PDF generation

## 📁 Project Structure

```
ai-meeting-assistant/
│
├── app.py                    # Streamlit web app — main entry point
├── main.py                   # CLI version (terminal only, no UI)
├── requirements.txt
├── .env                       # API keys (not committed)
│
├── core/
│   ├── transcriber.py         # Whisper + Sarvam AI transcription routing
│   ├── summarizer.py          # Map-reduce summary + title generation
│   ├── extractor.py           # Action items, decisions, questions, sentiment, minutes
│   ├── rag_engine.py          # LCEL RAG chain — retrieval + grounded generation
│   ├── vector_store.py        # ChromaDB store — wiped & rebuilt every run
│   └── exporter.py            # PDF report generation (ReportLab)
│
└── utils/
    └── audio_processor.py     # YouTube download, file conversion, chunking
```

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org) installed and on your PATH
- A [Mistral API key](https://console.mistral.ai)
- (Optional) A [Sarvam AI API key](https://sarvam.ai) — only needed for Hinglish transcription

### Install

```bash
git clone <your-repo-url>
cd ai-meeting-assistant
uv pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_key_here
SARVAM_API_KEY=your_sarvam_key_here
WHISPER_MODEL=small
SARVAM_STT_MODEL=saaras:v2.5
```

| Variable | Required | Description |
|---|---|---|
| `MISTRAL_API_KEY` | ✅ Yes | Powers summarisation, extraction, sentiment, and the chatbot |
| `SARVAM_API_KEY` | Only for Hinglish | Powers Hindi/Hinglish transcription |
| `WHISPER_MODEL` | No — default `small` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large` |
| `SARVAM_STT_MODEL` | No — default `saaras:v2.5` | Sarvam transcription model version |

### Run

**Web app:**
```bash
uv run streamlit run app.py
```
Open `http://localhost:8501`.

**CLI version:**
```bash
uv run python main.py
```

## 🚀 How It Works — Step by Step

1. Paste a YouTube URL or local file path into the sidebar, pick a language
2. Audio is downloaded (or converted) and split into 10-minute chunks
3. Each chunk is transcribed — Whisper locally for English, Sarvam AI in the cloud for Hinglish
4. The full transcript is summarised via map-reduce (chunk-level summaries combined into one)
5. Action items, key decisions, open questions, and sentiment are extracted in parallel calls
6. `vector_db/` is wiped, the transcript is chunked and embedded, and a fresh ChromaDB store is built
7. Results render in the UI — generate formal minutes, export to PDF, or ask the chatbot anything
8. Chatbot questions are embedded, the top-4 most relevant chunks are retrieved, and Mistral answers strictly from that context

## 🧠 Key Design Decisions

**Why wipe and rebuild the vector store on every run instead of using separate collections per meeting?**
The UI only ever shows one active meeting at a time, so there's never a real need for multiple meetings' data to coexist. A single fixed collection that's deleted and rebuilt fresh on each analysis is simpler, self-cleaning (no disk growth), and removes an entire category of bugs where stale chunks from a previous meeting leak into the chatbot's answers.

**Why route English and Hinglish to two different transcription engines?**
Whisper runs fully offline and handles clean English well, but struggles with Hindi-English code-switching. Sarvam AI is purpose-built for Indian languages and natively translates mixed Hindi/English speech into clean English output — using it only for Hinglish keeps the common case (English) fast and free, while Hinglish meetings still get accurate results.

**Why explicitly prompt-engineer against markdown formatting in every LLM call?**
Left unguided, LLMs default to heavy markdown (`###`, `**bold**`, bullet symbols) that reads as obviously AI-generated, especially once exported to PDF. Every summarisation, extraction, and minutes-generation prompt instructs the model to write in plain, human-sounding prose instead — and the PDF exporter additionally strips any markdown that slips through as a safety net.

**Why a live, per-step sidebar instead of a single progress bar?**
Meeting analysis involves several genuinely separate stages (audio → transcription → summary → extraction → sentiment → indexing) that can each fail independently and take very different amounts of time. Surfacing each stage individually, updating the moment it starts and finishes, makes it obvious where the pipeline is and where it failed, rather than a generic spinner.

**Why auto-clean `__pycache__` on every app start?**
During active development, stale compiled bytecode can occasionally cause edited files to not take effect until the cache is cleared. Clearing it automatically on every launch trades a few milliseconds of startup time for the guarantee that the code running is always the code on disk.

## 🔮 Roadmap

- [ ] Speaker diarization
- [ ] Multi-meeting search and comparison
- [ ] DOCX export alongside PDF
- [ ] GPU-accelerated Whisper auto-detection
- [ ] Streaming chatbot responses

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

## 📄 License

Add a license of your choice (MIT, Apache 2.0, etc.) before distributing.

## 👨‍💻 Author

Built by **Sonu Kumar**

⭐ If you found this useful, give it a star!