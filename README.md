# DocuMind AI

I built this to try out a simple idea: ask a question about a PDF and be able to jump to the page the answer came from. You can search for passages without an API key or use OpenAI to get an answer with sources.

## Run it

Use Python 3.12.

```bash
git clone https://github.com/vysakhvijay22/documind-ai.git
cd documind-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the virtual environment steps.

## Try the sample

Click **Load sample PDF** to open the [Harbor Bike Club guide](demo/Harbor_Bike_Club.pdf). The first run downloads the embedding model.

- Ask **How far in advance should I cancel a workshop booking?** Page 2 says at least 24 hours before it starts.
- Ask **How much is the refundable deposit for borrowing a bike?** Page 3 says £20.
- Try asking for the club's phone number in **AI answer** mode. The guide doesn't give one.

For **AI answer**, enter your own OpenAI key in the sidebar, or copy [`.env.example`](.env.example) to `.env` and set `OPENAI_API_KEY`. This mode sends your question and the matching excerpts to OpenAI and can incur API charges. You can also ask a follow-up like **Where do I send it?** after asking how to cancel. Page 2 gives `workshops@harborbike.example`.

## Where to look in the code

- [`app.py`](app.py) is the Streamlit app.
- [`documind/retrieval.py`](documind/retrieval.py) reads each PDF with PyPDF and splits the text with LangChain, keeping the file and page number. It uses a local BGE embedding model and FAISS to find up to four matching passages.
- [`documind/answers.py`](documind/answers.py) handles follow-up questions and checks that citations point to the passages the model was given. Open the source to see whether it actually supports the answer.

It works best with text-based PDFs in English. Scanned pages need OCR first. You can load up to five PDFs, 15 MB each, with 300 pages and 2,500 passages across the set. Loading a new set resets the chat.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The [tests](tests/test_documind.py) use test embeddings and a mock chat model, so they don't need an API key or model download. For a quick manual check, see if the right page shows up in the search results and whether AI answer says when the guide doesn't have enough information.

To host it on [Streamlit Community Cloud](https://share.streamlit.io/), use `main`, `app.py` and Python 3.12. The host processes uploaded files. To keep document processing on your computer, run it locally in **Passage search** mode.
