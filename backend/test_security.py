import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.security import (
    assessment_token_digest,
    assessment_token_matches,
    new_assessment_token,
    upload_extension,
)
from stage4_explain import report


class SecurityHelpersTests(unittest.TestCase):
    def test_upload_filename_is_reduced_to_an_allowed_suffix(self):
        self.assertEqual(upload_extension("../../outside.png"), ".png")
        self.assertEqual(upload_extension("scan.NII.GZ"), ".nii.gz")
        self.assertIsNone(upload_extension("../../outside.txt"))

    def test_assessment_token_is_random_and_only_its_digest_is_stored(self):
        token = new_assessment_token()
        stored_digest = assessment_token_digest(token)

        self.assertNotEqual(token, stored_digest)
        self.assertTrue(assessment_token_matches(stored_digest, token))
        self.assertFalse(assessment_token_matches(stored_digest, "wrong-token"))

    def test_report_escapes_user_controlled_text(self):
        explanation = {
            "risk": "LOW",
            "subject": "<script>alert(1)</script>",
            "disclaimer": "<img src=x onerror=alert(1)>",
            "confidence": 0.9,
            "margin": 0.2,
            "probabilities": {"LOW": 0.9},
            "mri": {
                "probs_4class": {"safe": 0.9},
                "top_regions": [{"region": "<svg onload=alert(1)>", "importance": 0.1}],
            },
            "cognitive": {
                "features": {"<script>": "<b>value</b>"},
                "top_indicators": [{"input": "<iframe>", "drop": 0.2}],
            },
            "recommendations": ["<script>alert(2)</script>"],
            "fusion": {"mri_contribution": 0.5, "cognitive_contribution": 0.5},
        }
        with patch.dict(sys.modules, {"numpy": SimpleNamespace(array=lambda value: value)}):
            with patch.object(report, "_fig_b64", return_value="c2FmZQ=="):
                rendered = report.render_html(explanation, object(), object())

        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img src=x", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", rendered)


if __name__ == "__main__":
    unittest.main()
