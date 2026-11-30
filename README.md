# DocuMind AI

DocuMind AI is a document question-answering app built with Python, LangChain,
Hugging Face embeddings, FAISS, and Streamlit. Upload text-based PDFs, ask a
question, and open the source passage to check the answer against its page.

## Sample walkthrough

1. Open DocuMind and select **Load sample PDF** to index the fictional [Harbor Bike Club guide](demo/Harbor_Bike_Club.pdf).
2. In **Passage search** mode, select **How far in advance should I cancel a workshop booking?** This mode runs without an OpenAI key.
3. Open the result labelled **page 2** to verify the policy. Bookings should be cancelled **at least 24 hours before the workshop starts**.

## Try it locally

Open this folder in VS Code and use its terminal. Python 3.12 is recommended.

```bash
git clone https://github.com/vysakhvijay22/documind-ai.git
cd documind-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and
activate it with `.venv\Scripts\Activate.ps1`. If you already have the project
folder, start at the virtual environment step.

The first index build downloads the embedding model from Hugging Face.

For generated answers, select **AI answer** and enter your OpenAI API key in
the password field. You can also copy `.env.example` to `.env` and set
`OPENAI_API_KEY` there for local use. OpenAI API usage may incur charges.

| Try asking | Where to look |
| --- | --- |
| How far in advance should I cancel a workshop booking? | Page 2, at least 24 hours before the start |
| How much is the refundable deposit for borrowing a bike? | Page 3, GBP 20 |
| What is the club's phone number? | The sample does not provide one |
| Where do I send it? (after asking how to cancel, in AI answer mode) | Page 2, workshops@harborbike.example |

## How it works

1. **Ingest.** PyPDF extracts text page by page. LangChain splits it into
   overlapping passages while preserving each filename and page number.
2. **Index and retrieve.** FastEmbed runs the Hugging Face
   `BAAI/bge-small-en-v1.5` embedding model on CPU. FAISS searches normalized
   vectors and returns up to four matching passages.
3. **Answer.** Passage search shows ranked excerpts directly. In AI answer
   mode, LangChain uses recent questions to resolve follow-up references,
   then sends the search query and retrieved passages to OpenAI. DocuMind
   displays the cited excerpts or reports insufficient evidence if the model
   produces no valid sources.

The index and chat live in the current Streamlit session. Indexing a new set
of PDFs replaces both. The app supports up to five PDFs, 15 MB per file,
300 pages combined, and 2,500 passages. The embedding model is English-first.
Scanned pages need OCR before upload. Passage search always returns the
nearest passages, so check their relevance. Generated answers can still
misread a source even when they cite a valid page.

## Code tour

| File | What to look for |
| --- | --- |
| [app.py](app.py) | Streamlit interface, session state, and expandable source passages |
| [documind/retrieval.py](documind/retrieval.py) | PDF ingestion, page metadata, chunking, and FAISS search |
| [documind/answers.py](documind/answers.py) | Follow-up rewriting, structured answers, and citation checks |
| [tests/test_documind.py](tests/test_documind.py) | PDF parsing, attribution, and deterministic retrieval and answer tests |

## Checks

```bash
python -m unittest discover -s tests -v
```

These tests cover PDF ingestion, page attribution, FAISS retrieval, follow-up
rewriting, and citation validation with deterministic embeddings and a mock
chat model. No API key or embedding-model download is needed for the tests.

## Manual evaluation

The sample questions above cover direct answers, a follow-up, and a question
with no supporting evidence. For each answerable question, record whether
the expected page appears among the four retrieved passages. For generated
answers, check whether the cited passage supports the answer and whether the
app abstains when the PDF lacks the requested information. The automated
tests use a mock chat model. Real-model evaluation results are pending.

## Host it

On [Streamlit Community Cloud](https://share.streamlit.io/), deploy the
GitHub repository from branch `main`, choose `app.py` as the entrypoint and
select Python 3.12 in Advanced settings. Visitors can try passage search
without a key or use their own key for generated answers.

Use the fictional sample for a public demo. A hosted deployment processes
uploaded PDFs on the host. AI answer mode also sends questions and retrieved
excerpts to OpenAI. For local-only document processing, run the app on your
computer in Passage search mode.
