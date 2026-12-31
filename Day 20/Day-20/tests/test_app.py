"""Streamlit integration check: process a real sample and expose downloads."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class StreamlitTests(unittest.TestCase):
    def test_sample_tracking(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Smart Object Tracking System")
        self.assertTrue(app.button[0].disabled)
        app.radio[0].set_value("Try sample video").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.button[0].disabled)
        app.selectbox(key="sample_clip").set_value("05_bottles.mp4").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="sample_clip").value, "05_bottles.mp4")
        app.button[0].click().run(timeout=180)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        result = app.session_state["tracking_result"]
        self.assertEqual(result["summary"]["input"], "05_bottles.mp4")
        self.assertGreater(result["summary"]["unique_ids"], 0)
        self.assertEqual(result["summary"]["frames"], 144)
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.get("download_button")), 3)
        self.assertTrue(result["video"] and result["csv"] and result["json"])


if __name__ == "__main__":
    unittest.main()
