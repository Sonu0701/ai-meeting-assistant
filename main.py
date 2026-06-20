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
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI Meeting Assistant")

    chunks = process_input(source)
    transcript = transcribe_all(chunks, language)
    print(f"Transcription complete ({len(transcript)} chars). First 300:\n{transcript[:300]}\n")

    title        = generate_title(transcript)
    summary      = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions    = extract_key_decisions(transcript)
    questions    = extract_questions(transcript)
    sentiment    = analyze_sentiment(transcript)

    # build_rag_chain() wipes any previous meeting's vector data first,
    # so this is always isolated to the current transcript only.
    rag_chain = build_rag_chain(transcript)

    return {
        "title":          title,
        "transcript":     transcript,
        "summary":        summary,
        "action_items":   action_items,
        "key_decisions":  decisions,
        "open_questions": questions,
        "sentiment":      sentiment,
        "rag_chain":      rag_chain,
    }


if __name__ == "__main__":
    source   = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish) [english]: ").strip() or "english"
    result   = run_pipeline(source, language)

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"📌 Title:         {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print(f"\n💡 Sentiment:\n{result['sentiment']}")
    print(sep)

    gen = input("\nGenerate formal meeting minutes? (y/n) [n]: ").strip().lower()
    if gen == "y":
        minutes = format_meeting_minutes(
            title=result["title"],
            summary=result["summary"],
            action_items=result["action_items"],
            key_decisions=result["key_decisions"],
            open_questions=result["open_questions"],
            sentiment=result["sentiment"],
            transcript=result["transcript"],
        )
        print(f"\n📄 Meeting Minutes:\n{minutes}")

    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")