import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

RAG_SYSTEM_PROMPT = """You are an expert meeting assistant. Answer the user's question \
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: \
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def _build_chain_from_retriever(retriever):
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def build_rag_chain(transcript: str):
    """
    Build the RAG chain for the current meeting.
    build_vector_store() wipes any previous meeting's data first, so this
    always reflects ONLY the transcript just passed in.
    """
    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=4)
    return _build_chain_from_retriever(retriever)


def load_rag_chain():
    """Reconnect to the current meeting's vector store (e.g. after a Streamlit rerun).
    Safe because there is only ever one meeting's data on disk at a time."""
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=4)
    return _build_chain_from_retriever(retriever)


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer