from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppTests(unittest.TestCase):
    def test_punctuation_only_job_description_is_rejected(self):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        sample_resume = PROJECT_ROOT / "data" / "sample_resume.txt"
        app.file_uploader[0].set_value(
            ("sample_resume.txt", sample_resume.read_bytes(), "text/plain")
        )
        app.text_area[0].set_value("---")
        app.button[0].click().run()

        self.assertFalse(app.exception, [item.value for item in app.exception])
        self.assertTrue(
            any("readable words or numbers" in item.value for item in app.error)
        )

    def test_old_session_result_is_discarded_without_crashing(self):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        app.session_state["analysis_result"] = {
            "details": {"candidate_name": "Old result"}
        }
        app.run()

        self.assertFalse(app.exception, [item.value for item in app.exception])
        self.assertIsNone(app.session_state.get("analysis_result"))
        self.assertTrue(
            any("previous analysis is out of date" in item.value for item in app.info)
        )

if __name__ == "__main__":
    unittest.main()
