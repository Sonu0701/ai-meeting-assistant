from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.6,
    )


def build_chain(system_prompt: str):
    llm = get_llm()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )


def extract_action_items(transcript: str) -> str:
    chain = build_chain(
        "You are a meeting assistant writing notes for a colleague. "
        "From the transcript, list any action items — things someone needs to do after this meeting. "
        "Write each one as a plain sentence starting with a verb, like 'Send the proposal to...' or "
        "'Follow up with John about...'. Number each item. No markdown, no bold text, no symbols. "
        "If there are no action items, write: No action items came up in this meeting."
    )
    return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        "You are a meeting assistant writing notes for a colleague. "
        "From the transcript, list the key decisions that were made or agreed upon. "
        "Write each one as a plain sentence. Number each item. "
        "No markdown, no bold text, no symbols like ■ or **. "
        "If no decisions were made, write: No specific decisions were made in this meeting."
    )
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        "You are a meeting assistant writing notes for a colleague. "
        "From the transcript, list any questions that came up but were not fully answered, "
        "or topics that need follow-up. Write each as a plain sentence. Number each item. "
        "No markdown, no bold text, no symbols. "
        "If none, write: No open questions or follow-ups were identified."
    )
    return chain.invoke(transcript)


def analyze_sentiment(transcript: str) -> str:
    chain = build_chain(
        "You are a meeting analyst writing a brief note about the tone of a meeting. "
        "In 3-4 plain sentences, describe: the overall mood, the energy level, whether it felt "
        "collaborative or one-sided, and one sentence capturing the overall atmosphere. "
        "Write naturally, as a human observer would. No bullet points, no bold, no markdown symbols. "
        "Example style: 'The meeting had a positive and energetic tone throughout. The speaker was "
        "clearly motivated and kept the audience engaged. There were no tensions or disagreements. "
        "Overall it felt more like a motivational session than a traditional meeting.'"
    )
    return chain.invoke(transcript)


def format_meeting_minutes(
    title: str,
    summary: str,
    action_items: str,
    key_decisions: str,
    open_questions: str,
    sentiment: str,
    transcript: str,
) -> str:
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a professional meeting secretary writing formal minutes. "
            "Write in clear, natural, human-sounding English — like a real person took these notes. "
            "Do NOT use markdown symbols like ###, **, ■, or excessive formatting. "
            "Use plain section headings followed by a colon. Write in complete sentences and short paragraphs. "
            "Do not start sentences with 'It was noted that' or 'It was agreed that' — be direct. "
            "The minutes should feel like a well-written document, not an AI output.",
        ),
        (
            "human",
            """Write professional meeting minutes for the following meeting:

Title: {title}

Summary of what was discussed:
{summary}

Action Items:
{action_items}

Decisions Made:
{key_decisions}

Open Questions:
{open_questions}

Meeting Atmosphere:
{sentiment}

Structure the minutes with these sections:
1. Meeting Overview
2. What Was Discussed
3. Decisions Made
4. Action Items
5. Open Questions and Follow-ups
6. Meeting Atmosphere

Keep it concise, professional, and human-sounding.""",
        ),
    ])

    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": key_decisions,
        "open_questions": open_questions,
        "sentiment": sentiment,
    })