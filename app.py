import shutil
import os

# Auto-clean stale __pycache__ folders on every startup so file edits
# always take effect immediately (avoids "old code still running" bugs).
for _d in ["core/__pycache__", "utils/__pycache__", "__pycache__"]:
    shutil.rmtree(_d, ignore_errors=True)

import streamlit as st
import time
from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
    analyze_sentiment,
    format_meeting_minutes,
)
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question
from core.exporter import export_pdf

load_dotenv()

st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');
:root {
    --bg: #0a0a0f; --surface: #111118; --surface-2: #1a1a25;
    --border: #2a2a3a; --accent: #7c3aed; --accent-glow: #9f67ff;
    --accent-2: #06b6d4; --text: #e8e8f0; --text-muted: #7070a0;
    --success: #10b981; --warning: #f59e0b; --danger: #ef4444;
}
html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; background-color: var(--bg) !important; color: var(--text) !important; }
.stApp { background: var(--bg) !important; }
.stApp::before {
    content: ''; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background-image: linear-gradient(rgba(124,58,237,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(124,58,237,0.03) 1px, transparent 1px);
    background-size: 40px 40px; pointer-events: none; z-index: 0;
}
[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--border) !important; }
[data-testid="stSidebar"] * { color: var(--text) !important; }
h1,h2,h3,h4,h5,h6 { font-family: 'Syne', sans-serif !important; color: var(--text) !important; }
.hero-title {
    font-family: 'Syne', sans-serif; font-size: clamp(2rem,5vw,3.5rem); font-weight: 800; line-height: 1.1; margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-sub { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: var(--text-muted); letter-spacing: 0.2em; text-transform: uppercase; margin-top: 0.5rem; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem; position: relative; overflow: hidden; transition: border-color 0.2s; }
.card:hover { border-color: var(--accent); }
.card::before { content: ''; position: absolute; top: 0; left: 0; width: 3px; height: 100%; background: linear-gradient(180deg, var(--accent), var(--accent-2)); }
.card-title { font-family: 'Syne', sans-serif; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 0.75rem; }
.card-content { font-size: 0.875rem; line-height: 1.7; color: var(--text); }
.badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.65rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; }
.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.3); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2); border: 1px solid rgba(6,182,212,0.3); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success); border: 1px solid rgba(16,185,129,0.3); }
.badge-amber  { background: rgba(245,158,11,0.15); color: var(--warning); border: 1px solid rgba(245,158,11,0.3); }
.stTextInput > div > div > input, .stSelectbox > div > div {
    background: var(--surface-2) !important; border: 1px solid var(--border) !important;
    border-radius: 8px !important; color: var(--text) !important; font-family: 'JetBrains Mono', monospace !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important; color: white !important;
    border: none !important; border-radius: 8px !important; font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important; font-size: 0.875rem !important; letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important; transition: all 0.2s !important; text-transform: uppercase !important;
}
.stButton > button:hover { transform: translateY(-1px) !important; box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important; }
.step-bar {
    display: flex; align-items: center; gap: 0.75rem; padding: 0.6rem 1rem;
    background: var(--surface-2); border-radius: 8px; margin: 0.3rem 0;
    border: 1px solid var(--border); font-size: 0.8rem;
}
.step-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.dot-active  { background: var(--accent-glow); box-shadow: 0 0 8px var(--accent-glow); animation: pulse 1.5s infinite; }
.dot-done    { background: var(--success); }
.dot-pending { background: var(--border); }
.dot-error   { background: var(--danger); }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
.chat-container { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; max-height: 420px; overflow-y: auto; margin-bottom: 1rem; }
.chat-msg { margin-bottom: 1rem; display: flex; flex-direction: column; gap: 0.2rem; }
.chat-label { font-size: 0.65rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; }
.chat-bubble { display: inline-block; padding: 0.6rem 1rem; border-radius: 10px; font-size: 0.85rem; line-height: 1.6; max-width: 90%; }
.user-label { color: var(--accent-glow); } .bot-label { color: var(--accent-2); }
.user-bubble { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.25); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.1); border: 1px solid rgba(6,182,212,0.2); align-self: flex-start; }
.transcript-box { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 1.25rem; font-size: 0.82rem; line-height: 1.8; max-height: 300px; overflow-y: auto; color: var(--text-muted); white-space: pre-wrap; word-break: break-word; }
hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 1.5rem 0 !important; }
.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "rag_chain": None,
    "chat_history": [],
    "pipeline_done": False,
    "pipeline_steps": {},
    "minutes": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

PIPELINE_STEPS = [
    ("audio",      "🔊", "Audio Processing"),
    ("transcript", "📝", "Transcription"),
    ("title",      "🏷️",  "Title Generation"),
    ("summary",    "📋", "Summarisation"),
    ("extract",    "🔍", "Extraction"),
    ("sentiment",  "💡", "Sentiment Analysis"),
    ("rag",        "🧠", "RAG Engine"),
]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.6rem">🎬 AI<br>Meeting</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input</span>', unsafe_allow_html=True)

    input_mode = st.radio("Source", ["YouTube URL", "Upload file"], horizontal=True, label_visibility="collapsed")

    uploaded_file = None
    source = ""
    if input_mode == "YouTube URL":
        source = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...", label_visibility="collapsed")
    else:
        uploaded_file = st.file_uploader(
            "Upload audio/video", type=["mp3", "wav", "mp4", "m4a", "webm", "ogg"], label_visibility="collapsed"
        )

    language = st.selectbox("Language", ["english", "hinglish"], index=0)
    run_btn = st.button("⚡  Analyse", use_container_width=True)

    st.markdown("---")
    st.markdown('<span class="badge badge-green">Pipeline Status</span>', unsafe_allow_html=True)

    # Live step placeholders — one per step, always visible
    step_placeholders = {}
    for key, icon, label in PIPELINE_STEPS:
        step_placeholders[key] = st.empty()

    def render_all_steps():
        for key, icon, label in PIPELINE_STEPS:
            s = st.session_state.pipeline_steps.get(key, "pending")
            dot = {"active": "dot-active", "done": "dot-done", "error": "dot-error"}.get(s, "dot-pending")
            step_placeholders[key].markdown(f"""
            <div class="step-bar">
                <div class="step-dot {dot}"></div>
                <span>{icon} {label}</span>
            </div>""", unsafe_allow_html=True)

    render_all_steps()

    # Export
    if st.session_state.pipeline_done and st.session_state.result:
        st.markdown("---")
        st.markdown('<span class="badge badge-amber">Export</span>', unsafe_allow_html=True)
        pdf_bytes = export_pdf(
            st.session_state.result,
            minutes=st.session_state.get("minutes", ""),
        )
        st.download_button(
            label="📄  Download PDF",
            data=pdf_bytes,
            file_name=f"{st.session_state.result.get('title','meeting')[:40]}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

# ── Main ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">AI Meeting Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Transcribe · Summarise · Chat with your meetings</div>', unsafe_allow_html=True)
st.markdown("---")


def set_step(key, state):
    st.session_state.pipeline_steps[key] = state
    # Re-render all steps immediately so sidebar updates live
    render_all_steps()


# ── Pipeline ─────────────────────────────────────────────────────────────────
if run_btn:
    has_valid_input = (input_mode == "YouTube URL" and source.strip()) or \
                       (input_mode == "Upload file" and uploaded_file is not None)

    if not has_valid_input:
        st.error("Please provide a YouTube URL or upload a file.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.rag_chain = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        st.session_state.minutes = ""
        render_all_steps()

        progress = st.empty()

        try:
            progress.info("⚙️ Pipeline running…")

            set_step("audio", "active")
            if input_mode == "Upload file" and uploaded_file is not None:
                os.makedirs("uploads", exist_ok=True)
                saved_path = os.path.join("uploads", uploaded_file.name)
                with open(saved_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                chunks = process_input(saved_path)
            else:
                chunks = process_input(source)
            set_step("audio", "done")

            set_step("transcript", "active")
            transcript = transcribe_all(chunks, language)
            set_step("transcript", "done")

            set_step("title", "active")
            title = generate_title(transcript)
            set_step("title", "done")

            set_step("summary", "active")
            summary = summarize(transcript)
            set_step("summary", "done")

            set_step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions    = extract_key_decisions(transcript)
            questions    = extract_questions(transcript)
            set_step("extract", "done")

            set_step("sentiment", "active")
            sentiment = analyze_sentiment(transcript)
            set_step("sentiment", "done")

            set_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            st.session_state.rag_chain = rag_chain
            set_step("rag", "done")

            st.session_state.result = {
                "title": title, "transcript": transcript, "summary": summary,
                "action_items": action_items, "key_decisions": decisions,
                "open_questions": questions, "sentiment": sentiment,
            }
            st.session_state.pipeline_done = True
            progress.success("✅ Analysis complete!")
            time.sleep(0.8)
            progress.empty()
            st.rerun()

        except Exception as e:
            for k, _, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "error"
            render_all_steps()
            progress.error(f"❌ Error: {e}")
            st.exception(e)


# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    st.markdown(f"""
    <div class="card">
        <div class="card-title">📌 Session Title</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:var(--text)">{r['title']}</div>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2], gap="medium")
    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Summary</div>
            <div class="card-content">{r['summary']}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        with st.expander("📝 Full Transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{r["transcript"]}</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content">{r['action_items']}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content">{r['key_decisions']}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content">{r['open_questions']}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card">
        <div class="card-title">💡 Meeting Sentiment & Atmosphere</div>
        <div class="card-content">{r['sentiment']}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Meeting Minutes
    st.markdown('<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:1rem">📄 Formal Meeting Minutes</div>', unsafe_allow_html=True)
    if not st.session_state.minutes:
        if st.button("📝 Generate Meeting Minutes", use_container_width=False):
            with st.spinner("Formatting professional meeting minutes…"):
                st.session_state.minutes = format_meeting_minutes(
                    title=r["title"], summary=r["summary"],
                    action_items=r["action_items"], key_decisions=r["key_decisions"],
                    open_questions=r["open_questions"], sentiment=r["sentiment"],
                    transcript=r["transcript"],
                )
            st.rerun()
    else:
        st.markdown(f"""
        <div class="card">
            <div class="card-content" style="white-space:pre-wrap">{st.session_state.minutes}</div>
        </div>""", unsafe_allow_html=True)
        if st.button("🔄 Regenerate Minutes"):
            st.session_state.minutes = ""
            st.rerun()

    st.markdown("---")

    # ── RAG Chat ─────────────────────────────────────────────────────────────
    st.markdown('<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:1rem">💬 Chat with your Meeting</div>', unsafe_allow_html=True)

    # Suggested questions
    st.markdown('<div style="color:var(--text-muted);font-size:0.75rem;margin-bottom:0.5rem">💡 Try asking:</div>', unsafe_allow_html=True)
    sq_cols = st.columns(3)
    suggestions = [
        "What were the main topics discussed?",
        "What action items were mentioned?",
        "What tools were recommended?",
    ]
    for i, suggestion in enumerate(suggestions):
        with sq_cols[i]:
            if st.button(suggestion, key=f"sq_{i}", use_container_width=True):
                # Rebuild chain if needed (always reconnects to THIS meeting's collection)
                if st.session_state.rag_chain is None:
                    with st.spinner("Reconnecting…"):
                        st.session_state.rag_chain = load_rag_chain()
                with st.spinner("Thinking…"):
                    answer = ask_question(st.session_state.rag_chain, suggestion)
                st.session_state.chat_history.append({"role": "user", "content": suggestion})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()

    # Chat history
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += f'<div class="chat-msg" style="align-items:flex-end"><span class="chat-label user-label">You</span><div class="chat-bubble user-bubble">{msg["content"]}</div></div>'
            else:
                chat_html += f'<div class="chat-msg" style="align-items:flex-start"><span class="chat-label bot-label">🤖 Assistant</span><div class="chat-bubble bot-bubble">{msg["content"]}</div></div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2rem">
            <div style="font-size:2rem;margin-bottom:0.5rem">💬</div>
            <div style="color:var(--text-muted);font-size:0.85rem">Ask anything about your meeting transcript</div>
        </div>""", unsafe_allow_html=True)

    # Chat input
    chat_col1, chat_col2 = st.columns([5, 1], gap="small")
    with chat_col1:
        user_input = st.text_input("Your question", placeholder="What were the main decisions made?", label_visibility="collapsed", key="chat_input")
    with chat_col2:
        send_btn = st.button("Send →", use_container_width=True)

    if send_btn and user_input.strip():
        if st.session_state.rag_chain is None:
            with st.spinner("Reconnecting to knowledge base…"):
                st.session_state.rag_chain = load_rag_chain()
        with st.spinner("Thinking…"):
            answer = ask_question(st.session_state.rag_chain, user_input.strip())
        st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:5rem 2rem;text-align:center">
        <div style="font-size:4rem;margin-bottom:1rem">🎬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:700;color:var(--text);margin-bottom:0.5rem">Ready to Analyse</div>
        <div style="color:var(--text-muted);font-size:0.85rem;max-width:380px;line-height:1.7">
            Paste a YouTube URL or local file path in the sidebar, choose your language, and hit <strong>Analyse</strong>.
        </div>
        <div style="margin-top:2rem;display:flex;gap:1rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Transcription</span>
            <span class="badge badge-cyan">Summarisation</span>
            <span class="badge badge-green">RAG Chat</span>
            <span class="badge badge-amber">Sentiment</span>
        </div>
    </div>""", unsafe_allow_html=True)