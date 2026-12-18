from __future__ import annotations
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
class E3SourceBundleTests(unittest.TestCase):
    def test_all_six_sources_match_manifest(self):
        manifest = json.loads((Path(__file__).with_name("w16_10_e3_source_pins.json")).read_text(encoding="utf-8"))
        pins = manifest["sha256"]
        self.assertEqual(len(pins), 6)
        for relative, expected in pins.items():
            with self.subTest(source=relative):
                source = ROOT / relative
                self.assertTrue(source.is_file(), str(source))
                actual = hashlib.sha256(source.read_bytes()).hexdigest()
                self.assertEqual(actual, expected)
if __name__ == "__main__":
    unittest.main(verbosity=2)
