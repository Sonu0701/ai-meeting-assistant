from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.7,  # slightly higher for more natural tone
    )


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    llm = get_llm()

    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript in plain, natural English. "
         "Write as a human note-taker would — no markdown headers, no bullet symbols like ■, "
         "no bold formatting. Just clear, flowing sentences."),
        ("human", "{text}"),
    ])
    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]
    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a professional meeting note-taker. Combine these partial summaries into "
            "one final, well-written meeting summary. Write in natural, human-sounding prose — "
            "like a colleague summarising a meeting for someone who missed it. "
            "Do NOT use markdown symbols like ###, **, ■, or bullet points. "
            "Do NOT start with phrases like 'Final Professional Meeting Summary'. "
            "Use short paragraphs. Be specific, clear, and direct. "
            "Organise naturally: what was discussed, what tools or ideas were highlighted, "
            "and what the key takeaways were.",
        ),
        ("human", "{text}"),
    ])
    combined_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combined_prompt
        | llm
        | StrOutputParser()
    )
    return combined_chain.invoke(combined)


def generate_title(transcript: str) -> str:
    llm = get_llm()
    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            (
                "system",
                "Based on the meeting transcript, generate a short, natural meeting title "
                "(max 8 words). Only return the title, nothing else. No quotes.",
            ),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )
    return title_chain.invoke(transcript[:2000])