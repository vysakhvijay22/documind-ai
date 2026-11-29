from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MAX_FILES = 5
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PAGES = 300
MAX_CHUNKS = 2_500


@dataclass(frozen=True)
class PdfFile:
    name: str
    data: bytes


@dataclass(frozen=True)
class DocumentIndex:
    store: FAISS
    file_count: int
    text_page_count: int
    chunk_count: int
    notices: list[str]


class IngestionError(ValueError):
    pass


def build_index(files: list[PdfFile], embeddings: Embeddings) -> DocumentIndex:
    if not 1 <= len(files) <= MAX_FILES:
        raise IngestionError(f"Select between 1 and {MAX_FILES} PDFs.")

    pages = []
    notices = []
    seen = set()
    total_pages = 0
    indexed_files = 0
    for file in files:
        if len(file.data) > MAX_FILE_BYTES:
            raise IngestionError(f"{file.name} exceeds the 15 MB file limit.")
        digest = sha256(file.data).digest()
        if digest in seen:
            notices.append(f"{file.name}: skipped duplicate PDF.")
            continue
        seen.add(digest)

        try:
            reader = PdfReader(BytesIO(file.data))
            if reader.is_encrypted:
                notices.append(f"{file.name}: skipped password-protected PDF.")
                continue
            total_pages += len(reader.pages)
            if total_pages > MAX_PAGES:
                raise IngestionError(f"Select PDFs with at most {MAX_PAGES} pages combined.")
            file_pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if content:
                    file_pages.append(Document(
                        page_content=content,
                        metadata={"file": file.name, "page": page_number},
                    ))
        except IngestionError:
            raise
        except (PyPdfError, OSError, RecursionError, ValueError):
            notices.append(f"{file.name}: skipped unreadable PDF.")
            continue

        skipped_pages = len(reader.pages) - len(file_pages)
        if skipped_pages:
            notices.append(f"{file.name}: {skipped_pages} page(s) had no extractable text.")
        if file_pages:
            pages.extend(file_pages)
            indexed_files += 1

    if not pages:
        raise IngestionError("No searchable text was found. " + " ".join(notices))

    splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=120)
    chunks = splitter.split_documents(pages)
    if len(chunks) > MAX_CHUNKS:
        raise IngestionError(f"The PDFs produced more than {MAX_CHUNKS:,} passages. Use smaller documents.")

    return DocumentIndex(
        store=FAISS.from_documents(chunks, embeddings, normalize_L2=True),
        file_count=indexed_files,
        text_page_count=len(pages),
        chunk_count=len(chunks),
        notices=notices,
    )


def retrieve(index: DocumentIndex, question: str, k: int = 4) -> list[Document]:
    return index.store.similarity_search(question, k=k)
