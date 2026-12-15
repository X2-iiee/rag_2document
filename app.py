import io
import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ==============================================================================
# 1. UI & PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="PDF RAG Assistant (Groq + FAISS)",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Chat with Your PDF (RAG Assistant)")
st.caption(
    "Upload a PDF document in the sidebar and ask questions grounded strictly in its content."
)

# Sidebar Configuration: API Key & File Uploader
with st.sidebar:
    st.header("⚙️ Configuration")

    # Automatically check Streamlit Secrets first for secure cloud deployment
    default_api_key = ""
    try:
        if "GROQ_API_KEY" in st.secrets:
            default_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        # st.secrets raises an error locally if no secrets.toml file exists
        pass

    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_api_key,
        type="password",
        placeholder="gsk_...",
        help="Enter your Groq API key or configure GROQ_API_KEY in Streamlit Secrets.",
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload a PDF Document",
        type=["pdf"],
        help="Select any text-based PDF file to analyze.",
    )

    # Clear chat history button for convenience
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ==============================================================================
# 2. DOCUMENT PREPROCESSING & VECTOR INDEXING (CACHED)
# ==============================================================================
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """
    Loads and caches the lightweight all-MiniLM-L6-v2 embedding model.
    Cached across sessions so it only loads once into RAM.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


def split_text_with_overlap(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """
    Splits a string into overlapping chunks of `chunk_size` characters
    with `overlap` characters shared between consecutive chunks.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Move forward by (chunk_size - overlap) to create the overlap window
        start += chunk_size - overlap

    return chunks


@st.cache_resource(show_spinner="Processing PDF and building FAISS index...")
def build_faiss_index(file_bytes: bytes, file_name: str):
    """
    Reads the PDF page-by-page, splits text into overlapping chunks prefixed
    with [Page X], embeds them, and builds an in-memory FAISS vector index.
    Keyed by (file_bytes, file_name) so new uploads rebuild automatically.
    """
    pdf_stream = io.BytesIO(file_bytes)
    reader = PdfReader(pdf_stream)

    all_chunks = []

    # Iterate through pages safely (1-indexed for human-readable citations)
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text()
        except Exception:
            # Skip corrupted or unreadable pages without crashing
            continue

        # Skip empty or scanned image-only pages that have no extractable text
        if not page_text or not page_text.strip():
            continue

        # Clean up excessive whitespace/newlines for cleaner chunking
        cleaned_text = " ".join(page_text.split())

        # Split page text into 800-char chunks with 100-char overlap
        page_chunks = split_text_with_overlap(cleaned_text, chunk_size=800, overlap=100)

        # Prefix each chunk with its exact page number for citations
        for chunk in page_chunks:
            all_chunks.append(f"[Page {page_num}] {chunk}")

    if not all_chunks:
        return None, []

    # Generate embeddings using the cached SentenceTransformer model
    model = load_embedding_model()
    embeddings = model.encode(all_chunks, convert_to_numpy=True)

    # Ensure float32 format as required by FAISS
    embeddings = np.array(embeddings, dtype="float32")

    # Initialize a flat L2 (Euclidean distance) FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, all_chunks


# ==============================================================================
# 3. RETRIEVAL & GROQ GENERATOR
# ==============================================================================
def retrieve_top_chunks(query: str, index: faiss.IndexFlatL2, chunks: list[str], k: int = 4) -> list[str]:
    """
    Embeds the user query and retrieves the top-k most relevant chunks from FAISS.
    """
    model = load_embedding_model()
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.array(query_embedding, dtype="float32")

    # Ensure k does not exceed the total number of available chunks
    num_chunks = min(k, len(chunks))
    _, indices = index.search(query_embedding, num_chunks)

    retrieved = [chunks[i] for i in indices[0] if i != -1]
    return retrieved


def generate_answer(query: str, retrieved_chunks: list[str], api_key: str) -> str:
    """
    Sends the retrieved chunks and user query to Groq's llama-3.1-8b-instant
    with strict grounding instructions.
    """
    client = Groq(api_key=api_key)

    context_block = "\n\n---\n\n".join(retrieved_chunks)

    system_prompt = (
        "You are a strict, accurate document assistant. Answer the user's question "
        "ONLY using the provided context chunks below.\n"
        "Rules:\n"
        "1. Do not use any outside knowledge, assumptions, or extrapolation.\n"
        "2. Always cite the page number(s) using the exact [Page X] tags found in the context.\n"
        "3. If the answer cannot be found in the provided context, you MUST reply with exactly: "
        '"I could not find this information in the uploaded document."'
    )

    user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

    chat_completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    return chat_completion.choices[0].message.content


# ==============================================================================
# 4. MAIN APPLICATION FLOW & CHAT INTERFACE
# ==============================================================================
# Initialize session state for persistent chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Reset chat history automatically if the user uploads a different file
if uploaded_file is not None:
    if st.session_state.get("current_file") != uploaded_file.name:
        st.session_state.current_file = uploaded_file.name
        st.session_state.messages = []

# Guardrails before allowing chat
if not groq_api_key:
    st.info("👈 Please enter your **Groq API Key** in the sidebar to get started.")
    st.stop()

if uploaded_file is None:
    st.info("👈 Please upload a **PDF document** in the sidebar to begin asking questions.")
    st.stop()

# Build or retrieve cached FAISS index for the uploaded PDF
file_bytes = uploaded_file.getvalue()
faiss_index, document_chunks = build_faiss_index(file_bytes, uploaded_file.name)

if faiss_index is None or not document_chunks:
    st.error(
        "No readable text could be extracted from this PDF. "
        "It may be empty or contain only scanned images without an OCR text layer."
    )
    st.stop()

st.sidebar.success(f"✅ Indexed **{len(document_chunks)}** chunks from *{uploaded_file.name}*")

# Render existing chat history (including the Classroom Teaching expander)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "chunks" in message:
            with st.expander("🔍 View Retrieved RAG Chunks"):
                for idx, chunk in enumerate(message["chunks"], start=1):
                    st.markdown(f"**Chunk {idx}:**")
                    st.info(chunk)

# Chat input box at the bottom of the screen
if user_query := st.chat_input("Ask a question about your uploaded PDF..."):
    # 1. Display and save user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Retrieve top 4 chunks and generate grounded response
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching document and generating answer..."):
                top_chunks = retrieve_top_chunks(
                    query=user_query,
                    index=faiss_index,
                    chunks=document_chunks,
                    k=4,
                )
                answer = generate_answer(
                    query=user_query,
                    retrieved_chunks=top_chunks,
                    api_key=groq_api_key,
                )

            st.markdown(answer)

            # 3. Classroom Teaching Feature: Display retrieved chunks
            with st.expander("🔍 View Retrieved RAG Chunks"):
                for idx, chunk in enumerate(top_chunks, start=1):
                    st.markdown(f"**Chunk {idx}:**")
                    st.info(chunk)

            # Save assistant response and retrieved chunks to session history
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "chunks": top_chunks,
                }
            )

        except Exception as e:
            st.error(f"An error occurred while communicating with Groq: {e}")
