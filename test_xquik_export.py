import unittest

from xquik_export import normalize_xquik_rows


class FakeFrame:
    def __init__(self, rows):
        self.rows = rows
        self.columns = list(rows[0].keys()) if rows else []

    def to_dict(self, orient):
        if orient != "records":
            raise ValueError("FakeFrame only supports records orientation")
        return self.rows


class XquikExportTest(unittest.TestCase):
    def test_normalizes_tweet_text(self):
        result = normalize_xquik_rows(
            FakeFrame([{"tweet_id": "1", "tweet_text": "Great launch"}])
        )
        self.assertEqual(result, [{"source_id": "1", "text": "Great launch"}])

    def test_skips_blank_text(self):
        result = normalize_xquik_rows(FakeFrame([{"text": ""}, {"text": "Useful"}]))
        self.assertEqual(result, [{"source_id": "row-2", "text": "Useful"}])

    def test_uses_populated_alias_when_primary_text_is_blank(self):
        result = normalize_xquik_rows(
            FakeFrame([{"text": "", "tweet_text": "Fallback text"}])
        )
        self.assertEqual(result, [{"source_id": "row-1", "text": "Fallback text"}])

    def test_normalizes_export_headers_and_missing_values(self):
        result = normalize_xquik_rows(
            FakeFrame([{"\ufeff Tweet_ID ": "<NA>", " Tweet_Text ": " Hello "}])
        )
        self.assertEqual(result, [{"source_id": "row-1", "text": "Hello"}])

    def test_returns_empty_frame_without_text_column(self):
        result = normalize_xquik_rows(FakeFrame([{"score": 1}]))
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
