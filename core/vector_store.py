import os
import shutil
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_embeddings_cache = None


def get_embeddings():
    """Cache the embedding model so it's only loaded once per process."""
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings_cache


def _wipe_store():
    """Completely remove any existing vector store on disk before rebuilding.
    This guarantees no leftover chunks from a previous meeting can survive."""
    if os.path.isdir(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)


def build_vector_store(transcript: str) -> Chroma:
    """
    Build the vector store for the CURRENT meeting only.

    FIX: Every call wipes the entire vector_db folder first, then creates
    a brand-new collection from scratch. This guarantees the store never
    contains chunks from a previous meeting — there is only ever one
    meeting's data in the index at a time, which matches how the app
    actually uses it (one active meeting at a time in the UI).
    """
    print("Wiping previous vector store (if any)...")
    _wipe_store()

    print("Building fresh vector store for this meeting...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    return vector_store


def load_vector_store() -> Chroma:
    """Reconnect to the current meeting's vector store (e.g. after a Streamlit rerun)."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )