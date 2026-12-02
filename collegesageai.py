# CollegeAdvisor compares colleges against a student's stated priorities and
# returns a grounded recommendation in JSON.


from dotenv import load_dotenv
load_dotenv()

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from college_advisor import best_college_json, parser, prompt


model = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    retries=2,
)


student_priorities = input(
    "What matters most to you when choosing a college? "
)
college_information = input(
    "Enter one or more college names, with any details you have: "
)

if not student_priorities.strip():
    raise SystemExit("Tell us what matters to you before comparing.")
if not college_information.strip():
    raise SystemExit("Enter at least one college name.")

final_prompt = prompt.invoke(
    {
        "student_priorities": student_priorities,
        "college_information": college_information,
        "format_instructions": parser.get_format_instructions(),
    }
)


try:
    res = model.invoke(final_prompt)
except Exception as exc:
    message = str(exc)
    if "401" in message or "403" in message or "api key" in message.lower():
        raise SystemExit(
            "Gemini API error: check that GOOGLE_API_KEY is valid and that "
            "the selected model is available for your account."
        ) from exc
    if (
        "429" in message
        or "quota" in message.lower()
        or "resource_exhausted" in message.lower()
    ):
        raise SystemExit(
            "Gemini API quota or rate limit reached. Wait for the limit to reset, "
            "then try again."
        ) from exc
    raise SystemExit(f"Gemini API request failed: {message}") from exc

# Convert model output into a Pydantic object
advice = parser.parse(res.content)
distinct_colleges = {
    college.name.strip().casefold()
    for college in advice.colleges
}
if not distinct_colleges:
    raise SystemExit(
        "Could not identify a college name. Enter at least one college clearly "
        "and try again."
    )
if (
    advice.recommended_college
    and advice.recommended_college.strip().casefold() not in distinct_colleges
):
    raise SystemExit(
        "The recommendation did not match a college in the comparison. "
        "Please try again."
    )

# JSON output
print(best_college_json(advice).model_dump_json(indent=2))
