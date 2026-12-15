import copy
import unittest

from gemma_es.mapping import check_mapping


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "index": "notes",
            "text_fields": {"title": 1.5, "doc.body": 1.0},
            "fields": {
                "equipment": {"path": "name.raw", "type": "keyword", "prefilter": True},
                "written": {"path": "created", "type": "date", "prefilter": False},
            },
            "vector_field": "embedding",
            "vector_dims": 128,
            "source_fields": ["title", "doc.body", "unmapped_details"],
        }
        self.props = {
            "title": {"type": "text"},
            "doc": {"properties": {"body": {"type": "text"}}},
            "name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
            "created": {"type": "date"},
            "embedding": {"type": "dense_vector", "dims": 128},
        }
        self.root = {"properties": self.props}
        self.mapping = {"notes-001": {"mappings": self.root}}

    def test_object_multifield_and_alias(self):
        self.props["title_actual"] = self.props["title"]
        self.props["title"] = {"type": "alias", "path": "title_actual"}
        self.assertEqual(check_mapping(self.cfg, self.mapping), [])

    def test_each_backing_index(self):
        self.mapping["notes-002"] = copy.deepcopy(self.mapping["notes-001"])
        del self.mapping["notes-002"]["mappings"]["properties"]["name"]
        errors = check_mapping(self.cfg, self.mapping)
        self.assertEqual(len(errors), 1)
        self.assertIn("notes-002", errors[0])
        self.assertIn("name.raw", errors[0])

    def test_detects_multiple_errors(self):
        self.root["_source"] = {"enabled": False}
        self.props["doc"]["type"] = "nested"
        self.props["title"]["index_options"] = "freqs"
        self.props["created"]["type"] = "text"
        self.props["name"]["fields"]["raw"]["type"] = "long"
        errors = check_mapping(self.cfg, self.mapping)
        self.assertEqual(len(errors), 5)
        for detail in ("_source", "nested", "match_phrase", "created", "name.raw"):
            self.assertIn(detail, "\n".join(errors))

    def test_doc_values_filtering(self):
        self.props["created"]["index"] = False
        self.assertEqual(check_mapping(self.cfg, self.mapping), [])
        self.props["created"]["doc_values"] = False
        self.assertIn("created", check_mapping(self.cfg, self.mapping)[0])

    def test_vector_errors_and_bm25_only(self):
        for bad in ({"index": False}, {"dims": 256}, {"dims": None},
                    {"element_type": "byte"}, {"type": "sparse_vector"}):
            with self.subTest(mapping=bad):
                self.props["embedding"] = {"type": "dense_vector", "dims": 128, **bad}
                errors = check_mapping(self.cfg, self.mapping)
                self.assertEqual(len(errors), 1)
                self.assertIn("embedding", errors[0])
                self.assertEqual(check_mapping(self.cfg, self.mapping, dense=False), [])

    def test_bad_responses(self):
        for mapping in (None, {}, {"bad": None}, {"bad": {"mappings": {}}}):
            with self.subTest(mapping=mapping):
                self.assertTrue(check_mapping(self.cfg, mapping))


if __name__ == "__main__":
    unittest.main()
