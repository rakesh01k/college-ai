import os

import streamlit as st
from dotenv import load_dotenv

from langchain_core.exceptions import OutputParserException
from langchain_google_genai import ChatGoogleGenerativeAI
from college_advisor import CollegeAdvice, best_college_json, parser, prompt

# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="CollegeAdvisor",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

MODEL_NAME = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
API_KEY_PRESENT = bool(os.getenv("GOOGLE_API_KEY"))

ACCENT = "#2563eb"
ACCENT_DARK = "#1e3a8a"


@st.cache_resource
def get_model(model_name: str):
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        retries=2,
    )


model = get_model(MODEL_NAME) if API_KEY_PRESENT else None

# --------------------------------------------------
# Session state
# --------------------------------------------------

if "result" not in st.session_state:
    st.session_state.result = None
if "raw_response" not in st.session_state:
    st.session_state.raw_response = None
if "error" not in st.session_state:
    st.session_state.error = None

# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            radial-gradient(circle at top left, {ACCENT}1f, transparent 35%),
            radial-gradient(circle at bottom right, {ACCENT}14, transparent 35%),
            #09090b;
        color: #fafafa;
    }}
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    header {{ background: transparent !important; }}

    .block-container {{
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }}

    .hero {{ text-align: center; padding: 1rem 0 2rem 0; }}

    .hero-icon {{
        width: 72px;
        height: 72px;
        margin: auto;
        border-radius: 22px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 38px;
        background: linear-gradient(135deg, {ACCENT}, {ACCENT_DARK});
        box-shadow: 0 10px 35px {ACCENT}4d;
    }}

    .hero h1 {{
        font-size: 2.2rem;
        font-weight: 800;
        margin: 1rem 0 0.3rem 0;
        letter-spacing: -1px;
    }}

    .hero p {{ color: #a1a1aa; font-size: 1rem; margin: 0; }}

    .college-card {{
        background: #18181b;
        border: 1px solid #27272a;
        border-radius: 16px;
        padding: 20px 22px;
        margin: 14px 0;
    }}

    .college-title {{
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 2px;
    }}

    .college-sub {{ color: #a1a1aa; font-size: 0.9rem; margin-bottom: 14px; }}

    .tag {{
        display: inline-block;
        background: {ACCENT}22;
        color: {ACCENT};
        border: 1px solid {ACCENT}55;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.8rem;
        margin: 2px 4px 2px 0;
    }}

    .field-label {{
        color: #a1a1aa;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 10px;
    }}

    .field-value {{ font-size: 0.98rem; }}

    .status-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        background: #22c55e;
        border-radius: 50%;
        margin-right: 7px;
    }}
    .status-dot.offline {{ background: #ef4444; }}

    .sidebar-card {{
        background: #18181b;
        border: 1px solid #27272a;
        border-radius: 14px;
        padding: 12px 14px;
        margin: 8px 0;
    }}

    .stButton > button {{
        border-radius: 10px;
        border: 1px solid #3f3f46;
        background: #18181b;
        color: #fafafa;
    }}
    .stButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}

    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Sidebar — API status and model
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🎓 CollegeAdvisor")

    if API_KEY_PRESENT:
        st.markdown(
            """
            <div class="sidebar-card">
                <span class="status-dot"></span><b>Online</b><br>
                <small style="color:#a1a1aa;">Ready to advise.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sidebar-card">
                <span class="status-dot offline"></span><b>Missing API key</b><br>
                <small style="color:#a1a1aa;">Set GOOGLE_API_KEY in your .env file.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Model")
    st.code(MODEL_NAME, language="text")

# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-icon">🎓</div>
        <h1>CollegeAdvisor</h1>
        <p>Compare colleges and get advice based on what matters to you.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Input
# --------------------------------------------------

student_priorities = st.text_area(
    "What matters to you?",
    height=100,
    placeholder=(
        "For example: I want to study computer science, need affordable fees, "
        "and prefer a college near home."
    ),
)

college_information = st.text_area(
    "College names and details",
    height=220,
    placeholder=(
        "Enter one or more college names. Add any details you have.\n\n"
        "College A: Stanford University\n"
        "College B: Massachusetts Institute of Technology"
    ),
)

st.caption(
    "College names alone are enough for a basic assessment. That information "
    "comes from the AI's general knowledge, not a live web lookup, and may be "
    "out of date. Verify fees, admissions, and courses with the college."
)

analyze_clicked = st.button(
    "✨ Get college advice",
    width="stretch",
    disabled=not API_KEY_PRESENT,
)

if analyze_clicked:
    st.session_state.result = None
    st.session_state.raw_response = None
    st.session_state.error = None

    if not student_priorities.strip():
        st.session_state.error = "Tell us what matters to you before getting advice."
    elif not college_information.strip():
        st.session_state.error = "Enter at least one college name."
    else:
        try:
            with st.spinner("Assessing colleges against your priorities..."):
                final_prompt = prompt.invoke(
                    {
                        "student_priorities": student_priorities,
                        "college_information": college_information,
                        "format_instructions": parser.get_format_instructions(),
                    }
                )
                res = model.invoke(final_prompt)

            try:
                advice = parser.parse(res.content)
                distinct_names = {
                    college.name.strip().casefold()
                    for college in advice.colleges
                }
                if not distinct_names:
                    st.session_state.raw_response = res.content
                    st.session_state.error = (
                        "I couldn't identify a college name. Enter at least one "
                        "college clearly and try again."
                    )
                elif (
                    advice.recommended_college
                    and advice.recommended_college.strip().casefold()
                    not in distinct_names
                ):
                    st.session_state.raw_response = res.content
                    st.session_state.error = (
                        "The recommendation did not match a college in the "
                        "comparison. Please try again."
                    )
                else:
                    st.session_state.result = advice
            except OutputParserException:
                st.session_state.raw_response = res.content
                st.session_state.error = (
                    "The advisor's reply couldn't be parsed into the expected "
                    "comparison. Raw response is shown below."
                )
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if "401" in message or "403" in message or "api key" in message.lower():
                st.session_state.error = (
                    "Gemini API error: check that GOOGLE_API_KEY is valid and "
                    "that the selected model is available for your account."
                )
            elif (
                "429" in message
                or "quota" in message.lower()
                or "resource_exhausted" in message.lower()
            ):
                st.session_state.error = (
                    "Gemini API quota or rate limit reached. Wait for the "
                    "limit to reset, then try again."
                )
            else:
                st.session_state.error = f"Request failed: {message}"

# --------------------------------------------------
# Output
# --------------------------------------------------

if st.session_state.error:
    st.error(st.session_state.error)
    if st.session_state.raw_response:
        st.code(st.session_state.raw_response, language="text")

if st.session_state.result:
    advice: CollegeAdvice = st.session_state.result

    st.subheader("Your recommendation")
    if advice.recommended_college:
        st.success("Best match based on your priorities:")
        st.text(advice.recommended_college)
    else:
        st.info("There isn't enough evidence for one clear recommendation.")
    st.text(advice.recommendation_reason)

    st.subheader(
        "College assessment"
        if len(advice.colleges) == 1
        else "College comparison"
    )
    comparison = [
        {
            "College": college.name,
            "Location": college.location or college.country or "Not provided",
            "Courses": ", ".join(college.courses_offered) or "Not provided",
            "Fees": college.fees or "Not provided",
            "Admission": college.admission_criteria or "Not provided",
            "Fit": college.preference_fit,
        }
        for college in advice.colleges
    ]
    st.dataframe(comparison, hide_index=True, width="stretch")

    for college in advice.colleges:
        with st.expander(college.name):
            st.markdown("**Overview**")
            st.text(college.overview)

            if college.strengths:
                st.markdown("**Strengths for you**")
                st.text("\n".join(f"- {item}" for item in college.strengths))

            if college.tradeoffs:
                st.markdown("**Tradeoffs to consider**")
                st.text("\n".join(f"- {item}" for item in college.tradeoffs))

            st.markdown("**How it matches your priorities**")
            st.text(college.preference_fit)

            if college.missing_information:
                st.markdown("**Information to verify**")
                st.text(
                    "\n".join(f"- {item}" for item in college.missing_information)
                )

            if college.website:
                st.markdown("**Website from supplied information**")
                st.text(college.website)

    if advice.next_steps:
        st.subheader("Suggested next steps")
        st.text("\n".join(f"- {item}" for item in advice.next_steps))

    with st.expander("View best-college JSON"):
        st.code(
            best_college_json(advice).model_dump_json(indent=2),
            language="json",
        )
