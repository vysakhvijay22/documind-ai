import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from langchain_core.embeddings import Embeddings

from documind.answers import GroundedAnswer, NO_EVIDENCE, SearchQuery, answer_question
from documind.retrieval import IngestionError, PdfFile, build_index, retrieve

DEMO = Path(__file__).resolve().parents[1] / "demo" / "Harbor_Bike_Club.pdf"


class TestEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        text = text.lower()
        return [float(term in text) for term in ("workshop", "deposit", "helmet")]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class DocuMindTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = PdfFile(DEMO.name, DEMO.read_bytes())
        cls.embeddings = TestEmbeddings()
        cls.index = build_index([cls.sample], cls.embeddings)

    def test_retrieves_cancellation_policy_with_filename_and_page(self):
        passage, = retrieve(self.index, "How can I cancel my workshop?", k=1)
        self.assertIn("at least 24 hours", passage.page_content)
        self.assertEqual(passage.metadata["page"], 2)
        self.assertEqual(passage.metadata["file"], self.sample.name)

    def test_skips_duplicate_and_broken_pdf(self):
        index = build_index(
            [self.sample, self.sample, PdfFile("broken.pdf", b"This is not a PDF")],
            self.embeddings,
        )
        self.assertEqual(index.file_count, 1)
        self.assertEqual(index.text_page_count, 3)
        self.assertEqual(len(index.notices), 2)

    def test_rejects_unreadable_upload_when_no_pages_remain(self):
        with self.assertRaisesRegex(IngestionError, "No searchable text"):
            build_index([PdfFile("broken.pdf", b"This is not a PDF")], self.embeddings)

    def test_rewrites_follow_up_before_retrieval_and_keeps_cited_source(self):
        model = Mock()
        rewrite = Mock()
        rewrite.invoke.return_value = SearchQuery(query="What is the workshop cancellation email?")
        generate = Mock()
        generate.invoke.return_value = GroundedAnswer(
            answer="Email workshops@harborbike.example [1].", source_ids=[1]
        )
        model.with_structured_output.side_effect = [rewrite, generate]
        reply = answer_question(self.index, "Where do I send it?", ["How can I cancel my workshop?"], model)

        passed_data = json.loads(generate.invoke.call_args.args[0][1][1])
        self.assertEqual(passed_data["question"], rewrite.invoke.return_value.query)
        self.assertIn("workshops@harborbike.example", reply.text)
        self.assertEqual([(number, doc.metadata["page"]) for number, doc in reply.sources], [(1, 2)])

    def test_abstains_without_valid_sources(self):
        for ids in ([], [99]):
            with self.subTest(source_ids=ids):
                model = Mock()
                model.with_structured_output.return_value.invoke.return_value = GroundedAnswer(
                    answer="Unsupported answer [99].", source_ids=ids
                )
                reply = answer_question(self.index, "What is the phone number?", [], model)
                self.assertEqual(reply.text, NO_EVIDENCE)
                self.assertEqual(reply.sources, [])


if __name__ == "__main__":
    unittest.main()
