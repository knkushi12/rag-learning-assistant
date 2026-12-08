import streamlit as st
import os
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

# Page settings
st.set_page_config(page_title="RAG Learning Assistant")

st.title("Technical Training Learning Assistant")

st.write(
    "Upload PDF documents and ask questions "
    "based on their contents."
)

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error(
        "Gemini API key not found. "
        "Configure GEMINI_API_KEY before using the app."
    )
    st.stop()

client = genai.Client(api_key=api_key)

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# Store document information
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None


# Extract text from PDF
def extract_text(pdf_files):

    all_pages = []

    for pdf in pdf_files:

        reader = PdfReader(pdf)

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text()

            if text:
                all_pages.append({
                    "text": text,
                    "source": pdf.name,
                    "page": page_number + 1
                })

    return all_pages


# Divide text into smaller chunks
def create_chunks(pages, chunk_size=150, overlap=30):

    chunks = []

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks


# Upload PDF documents
uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents"):

    if uploaded_files:

        with st.spinner("Reading and processing documents..."):

            pages = extract_text(uploaded_files)

            chunks = create_chunks(pages)

            if not chunks:
                st.error(
                    "No readable text was found in the PDFs."
                )
            else:

                texts = [chunk["text"] for chunk in chunks]

                embeddings = embedding_model.encode(
                    texts,
                    normalize_embeddings=True
                )

                embeddings = np.array(
                    embeddings,
                    dtype="float32"
                )

                index = faiss.IndexFlatIP(
                    embeddings.shape[1]
                )

                index.add(embeddings)

                st.session_state.chunks = chunks
                st.session_state.index = index

                st.success(
                    "Documents processed successfully!"
                )

    else:
        st.warning("Please upload at least one PDF.")


# Ask questions
st.subheader("Ask a Question")

question = st.text_input(
    "Enter your question about the uploaded documents"
)

if st.button("Get Answer"):

    if st.session_state.index is None:

        st.warning("Please process your documents first.")

    elif not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching for relevant information..."):

            # Convert question into embedding
            query_embedding = embedding_model.encode(
                [question],
                normalize_embeddings=True
            )

            query_embedding = np.array(
                query_embedding,
                dtype="float32"
            )

            # Retrieve relevant passages
            scores, indices = st.session_state.index.search(
                query_embedding,
                3
            )

            retrieved_chunks = []

            for score, idx in zip(scores[0], indices[0]):

                if idx >= 0 and score >= 0.30:
                    retrieved_chunks.append(
                        st.session_state.chunks[idx]
                    )

            if not retrieved_chunks:

                st.warning(
                    "I could not find sufficient supporting "
                    "information in the uploaded documents."
                )

            else:

                context = ""

                for chunk in retrieved_chunks:

                    context += (
                        "\nSource: " + chunk["source"]
                        + ", Page: " + str(chunk["page"])
                        + "\n" + chunk["text"] + "\n"
                    )

                prompt = f"""
                You are a technical learning assistant.

                Answer the user's question using ONLY the
                information in the context below.

                If the context does not contain enough
                information, clearly say that you cannot
                answer based on the uploaded documents.

                Do not invent facts or sources.

                Context:
                {context}

                Question:
                {question}
                """

                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )

                st.subheader("Answer")

                st.write(response.text)

                st.subheader("Sources")

                for chunk in retrieved_chunks:

                    st.write(
                        chunk["source"]
                        + " - Page "
                        + str(chunk["page"])
                    )
