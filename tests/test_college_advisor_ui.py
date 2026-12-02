import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from streamlit.testing.v1 import AppTest

from college_advisor import CollegeAdvice, best_college_json


APP_FILE = Path(__file__).resolve().parents[1] / "UIcollegesage.py"
ADVICE = {
    "colleges": [
        {
            "name": "North College",
            "location": "North City",
            "courses_offered": ["Computer Science"],
            "overview": "Offers computer science.",
            "strengths": ["Has the requested course."],
            "tradeoffs": [],
            "preference_fit": "Matches the student's subject priority.",
            "missing_information": ["Fees"],
        },
        {
            "name": "South Institute",
            "location": "South City",
            "courses_offered": ["Engineering"],
            "overview": "Offers engineering.",
            "strengths": [],
            "tradeoffs": ["The requested course is not listed."],
            "preference_fit": "Less direct match.",
            "missing_information": ["Fees"],
        },
    ],
    "recommended_college": "North College",
    "recommendation_reason": "It matches the stated subject priority.",
    "next_steps": ["Verify current fees."],
}


class CollegeAdvisorUITests(unittest.TestCase):
    def run_advisor(
        self,
        advice,
        college_information=(
            "College A: North College. College B: South Institute."
        ),
    ):
        response = AIMessage(content=json.dumps(advice))
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            with patch.object(
                ChatGoogleGenerativeAI, "invoke", return_value=response
            ):
                app = AppTest.from_file(str(APP_FILE)).run(timeout=20)
                app.text_area[0].set_value(
                    "I want computer science and affordable fees."
                )
                app.text_area[1].set_value(college_information)
                app.button[0].click().run(timeout=20)
        return app

    def test_compares_colleges_and_shows_recommendation(self):
        app = self.run_advisor(ADVICE)

        self.assertFalse(app.exception)
        self.assertTrue(any("Best match" in item.value for item in app.success))
        self.assertEqual(len(app.dataframe), 1)

    def test_json_contains_only_the_selected_college(self):
        advice = CollegeAdvice.model_validate(ADVICE)
        output = best_college_json(advice).model_dump_json()

        self.assertIn("North College", output)
        self.assertNotIn("South Institute", output)

    def test_json_has_no_college_when_there_is_no_clear_recommendation(self):
        advice = CollegeAdvice.model_validate(
            {**ADVICE, "recommended_college": None}
        )

        self.assertIsNone(best_college_json(advice).best_college)

    def test_name_only_single_college_gets_an_assessment(self):
        single_college = {
            **ADVICE,
            "colleges": [
                {
                    **ADVICE["colleges"][0],
                    "name": "University of North College",
                }
            ],
            "recommended_college": "University of North College",
        }
        app = self.run_advisor(
            single_college,
            college_information="University of North College",
        )

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.dataframe), 1)

    def test_recommendation_must_match_a_compared_college(self):
        app = self.run_advisor(
            {**ADVICE, "recommended_college": "Unknown College"}
        )

        self.assertTrue(
            any("did not match a college" in item.value for item in app.error)
        )


if __name__ == "__main__":
    unittest.main()
