import html
import os
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_mistralai import ChatMistralAI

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

MODEL_NAME = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
API_KEY_PRESENT = bool(os.getenv("MISTRAL_API_KEY"))

ACCENT = "#2563eb"
ACCENT_DARK = "#1e3a8a"

# --------------------------------------------------
# Schema
# --------------------------------------------------


class College(BaseModel):
    name: str
    established_year: Optional[str] = None
    location: Optional[str] = None
    country: Optional[str] = None
    affiliation: Optional[str] = None
    accreditation: Optional[str] = None
    courses_offered: List[str] = []
    departments: List[str] = []
    fees: Optional[str] = None
    ranking: Optional[str] = None
    admission_criteria: Optional[str] = None
    website: Optional[str] = None
    contact_info: Optional[str] = None
    overview: str


parser = PydanticOutputParser(pydantic_object=College)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are CollegeSage, an AI assistant specialized in analyzing colleges and universities.

Your task is to take raw, unstructured information about a college and
transform it into structured JSON data.

Follow these rules:

1. Extract information only from the provided text.
2. Do not invent information.
3. If information is missing, use null or an empty list where appropriate.
4. Generate a clean and concise overview.
5. Return the result according to these formatting instructions:

{format_instructions}
""",
        ),
        (
            "human",
            """
Analyze the following raw college information:

{college_text}
""",
        ),
    ]
)


@st.cache_resource
def get_model(model_name: str):
    return ChatMistralAI(model=model_name)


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
# Sidebar — status + saved colleges ("database")
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🎓 CollegeAdvisor")

    if API_KEY_PRESENT:
        st.markdown(
            """
            <div class="sidebar-card">
                <span class="status-dot"></span><b>Online</b><br>
                <small style="color:#a1a1aa;">Ready to analyze.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sidebar-card">
                <span class="status-dot offline"></span><b>Missing API key</b><br>
                <small style="color:#a1a1aa;">Set MISTRAL_API_KEY in your .env file.</small>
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
        <p>Paste a paragraph about a college — get clean, structured info back.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Input
# --------------------------------------------------

para = st.text_area(
    "College paragraph",
    height=180,
    placeholder="Paste a raw paragraph about the college here...",
    label_visibility="collapsed",
)

analyze_clicked = st.button(
    "✨ Analyze college",
    use_container_width=True,
    disabled=not API_KEY_PRESENT,
)

if analyze_clicked:
    st.session_state.result = None
    st.session_state.raw_response = None
    st.session_state.error = None

    if not para.strip():
        st.session_state.error = "Paste a paragraph about the college first."
    else:
        try:
            with st.spinner("Reading between the lines..."):
                final_prompt = prompt.invoke(
                    {
                        "college_text": para,
                        "format_instructions": parser.get_format_instructions(),
                    }
                )
                res = model.invoke(final_prompt)

            try:
                college = parser.parse(res.content)
                st.session_state.result = college
            except OutputParserException:
                st.session_state.raw_response = res.content
                st.session_state.error = (
                    "The model's reply couldn't be parsed into the expected "
                    "structure. Raw response is shown below."
                )
        except Exception as exc:  # noqa: BLE001
            st.session_state.error = f"Request failed: {exc}"

# --------------------------------------------------
# Output
# --------------------------------------------------

if st.session_state.error:
    st.error(st.session_state.error)
    if st.session_state.raw_response:
        st.code(st.session_state.raw_response, language="text")

if st.session_state.result:
    college: College = st.session_state.result

    course_tags = "".join(f'<span class="tag">{html.escape(c)}</span>' for c in college.courses_offered)
    dept_list = ", ".join(college.departments) if college.departments else "—"

    meta_bits = [
        b
        for b in [college.location, college.country, college.established_year]
        if b
    ]
    sub_line = " · ".join(meta_bits)

    st.markdown(
        f"""
        <div class="college-card">
            <div class="college-title">{html.escape(college.name)}</div>
            <div class="college-sub">{html.escape(sub_line)}</div>

            {course_tags}

            <div class="field-label">Affiliation</div>
            <div class="field-value">{html.escape(college.affiliation or '—')}</div>

            <div class="field-label">Accreditation</div>
            <div class="field-value">{html.escape(college.accreditation or '—')}</div>

            <div class="field-label">Departments</div>
            <div class="field-value">{html.escape(dept_list)}</div>

            <div class="field-label">Overview</div>
            <div class="field-value">{html.escape(college.overview)}</div>

            <div class="field-label">Ranking</div>
            <div class="field-value">{html.escape(college.ranking or '—')}</div>

            <div class="field-label">Fees</div>
            <div class="field-value">{html.escape(college.fees or '—')}</div>

            <div class="field-label">Admission criteria</div>
            <div class="field-value">{html.escape(college.admission_criteria or '—')}</div>

            <div class="field-label">Website</div>
            <div class="field-value">{html.escape(college.website or '—')}</div>

            <div class="field-label">Contact info</div>
            <div class="field-value">{html.escape(college.contact_info or '—')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View raw JSON"):
        st.code(college.model_dump_json(indent=2), language="json")
