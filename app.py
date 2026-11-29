import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_openai import ChatOpenAI

from documind.answers import Reply, answer_question, passage_search
from documind.retrieval import EMBEDDING_MODEL, MAX_FILES, IngestionError, PdfFile, build_index

DEMO_PDF = Path(__file__).resolve().parent / "demo" / "Harbor_Bike_Club.pdf"
DEMO_QUESTION = "How far in advance should I cancel a workshop booking?"
DEFAULT_MODEL = "gpt-4o-mini"


@st.cache_resource(show_spinner=False)
def get_embeddings() -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(model_name=EMBEDDING_MODEL, threads=2)


def show_reply(reply: Reply) -> None:
    st.text(reply.text)
    for number, passage in reply.sources:
        meta = passage.metadata
        name = meta["file"].replace("\n", " ")
        name = "".join("\\" + char if char in "\\`*_{}[]<>()!~" else char for char in name)
        with st.expander(f"[{number}] {name} · page {meta['page']}"):
            st.text(passage.page_content)


def main() -> None:
    st.set_page_config(page_title="DocuMind AI", page_icon="📄")
    load_dotenv()
    st.title("DocuMind AI")
    st.markdown("Ask questions about your PDFs and open the source passages behind each answer.")

    if "index" not in st.session_state:
        st.session_state.update(index=None, messages=[], is_demo=False, upload_version=0)

    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader(
            f"Upload up to {MAX_FILES} text-based PDFs",
            type="pdf",
            accept_multiple_files=True,
            key=f"pdfs_{st.session_state.upload_version}",
            help="15 MB per file and 300 pages combined. Scanned pages require OCR first.",
        )
        index_uploads = st.button("Index uploaded PDFs", disabled=not uploads, width="stretch")
        load_demo = st.button("Load sample PDF", width="stretch")
        clear = st.button("Clear documents and chat", width="stretch", disabled=st.session_state.index is None)
        st.divider()
        st.subheader("Answer mode")
        modes = ["Passage search", "AI answer"]
        mode = st.radio("Answer mode", modes, label_visibility="collapsed")
        api_key = ""
        if mode == "AI answer":
            api_key = st.text_input("OpenAI API key", type="password") or os.getenv("OPENAI_API_KEY", "")
            api_key = api_key.strip()
            st.caption("AI answers send your question and retrieved excerpts to OpenAI.")
            if not api_key:
                st.info("Enter an API key or use Passage search.")
        else:
            st.caption("Find source passages using local embeddings. No API key required.")

    if clear:
        st.session_state.update(index=None, messages=[], is_demo=False)
        st.session_state.upload_version += 1
        st.rerun()

    if index_uploads or load_demo:
        files = (
            [PdfFile(DEMO_PDF.name, DEMO_PDF.read_bytes())]
            if load_demo else [PdfFile(upload.name, upload.getvalue()) for upload in uploads]
        )
        try:
            with st.spinner("Extracting pages and building the search index…"):
                index = build_index(files, get_embeddings())
        except IngestionError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The search index could not be built. Try again and check that the embedding model can download.")
        else:
            st.session_state.update(index=index, messages=[], is_demo=load_demo)
            st.rerun()

    index = st.session_state.index
    if index is None:
        st.info("Upload a text-based PDF or load the sample PDF to start.")
    else:
        with st.sidebar:
            st.caption(f"Indexed {index.file_count} PDF(s), {index.text_page_count} text page(s), and {index.chunk_count} passage(s).")
            for notice in index.notices:
                st.text(notice)

    for question, reply in st.session_state.messages:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            show_reply(reply)

    ready = index is not None and (mode == "Passage search" or bool(api_key))
    use_example = False
    if st.session_state.is_demo and not st.session_state.messages:
        use_example = st.button(DEMO_QUESTION, disabled=not ready)

    question = st.chat_input("Ask about your PDFs", disabled=not ready, max_chars=1000)
    if use_example:
        question = DEMO_QUESTION
    if not question or not question.strip():
        return
    question = question.strip()

    try:
        with st.spinner("Searching the PDFs…"):
            if mode == "AI answer":
                model = ChatOpenAI(
                    api_key=api_key,
                    model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL,
                    timeout=30,
                    max_retries=1,
                )
                prior_questions = [previous for previous, _ in st.session_state.messages]
                reply = answer_question(index, question, prior_questions, model)
            else:
                reply = passage_search(index, question)
    except Exception:
        st.error("Couldn't complete that request. Check your connection and API settings, or try Passage search.")
        return

    st.session_state.messages.append((question, reply))
    st.rerun()


if __name__ == "__main__":
    main()
