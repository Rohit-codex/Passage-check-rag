import unittest

from raglab.core import Chunk, Document
from raglab.lexical_retrieval import LexicalRetriever


def document(id, text):
    return Document(id, text, "https://example.com/")


class LexicalRetrieverTests(unittest.TestCase):
    def rank(self, documents, question, k, chunks=None):
        if chunks is None:
            chunks = [Chunk(doc.id, 0, len(doc.text), doc.text) for doc in documents]
        return LexicalRetriever(chunks, {doc.id: doc for doc in documents}).rank(question, k)

    def test_title_tokens_and_inflection_find_matching_source(self):
        documents = [document("misc", "The options have the same behavior."),
                     document("request-headers", "The options have the same behavior.")]

        ranked = self.rank(documents, "How does the request header work?", 1)

        self.assertEqual(ranked[0].doc_id, "request-headers")
        self.assertEqual(ranked[0].text, documents[1].text)

    def test_markup_does_not_raise_an_unrelated_passage_rank(self):
        documents = [document("misc", '<a href="https://example.com/retry-delay">A link</a>'),
                     document("settings", "A retry delay controls when a task resumes.")]

        self.assertEqual(self.rank(documents, "retry delay", 1)[0].doc_id, "settings")

    def test_keeps_source_offsets_after_context_expansion(self):
        doc = document("settings", "Read the configuration. A retry delay controls when a task resumes.")
        start = doc.text.index("A retry")
        chunk = Chunk(doc.id, start, len(doc.text), doc.text[start:])

        ranked = self.rank([doc], "retry delay", 1, chunks=[chunk])

        self.assertEqual(ranked, [Chunk(doc.id, 0, len(doc.text), doc.text)])

    def test_compound_questions_retrieve_both_sources(self):
        documents = [document("settings", "The config file is stored in the project directory."),
                     document("logging", "The verbose flag enables additional logging.")]

        ranked = self.rank(documents, "Where is the config file stored, and which flag enables logging?", 2)

        self.assertEqual([chunk.doc_id for chunk in ranked], ["settings", "logging"])

    def test_searches_both_parts_when_linked_by_the_same_operation(self):
        documents = [document("settings", "A return code of 201 documents a successful creation."),
                     document("privacy", "The public output model omits the password."),
                     document("operations", "The same operation returns the public output model.")]
        ranked = self.rank(documents, "How do I return 201 on creation and on the same operation omit the password?", 2)
        self.assertEqual([chunk.doc_id for chunk in ranked], ["settings", "privacy"])
