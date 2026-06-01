import streamlit as st
import pandas as pd
import PyPDF2

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

model = load_model()

# ==========================================
# PDF READER
# ==========================================

def extract_text(pdf_file):

    reader = PyPDF2.PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text

    return text


# ==========================================
# MATCH SCORE
# ==========================================

def calculate_match_score(
        resume_text,
        jd_text
):

    resume_embedding = model.encode(
        resume_text
    )

    jd_embedding = model.encode(
        jd_text
    )

    similarity = cosine_similarity(
        [resume_embedding],
        [jd_embedding]
    )[0][0]

    return round(
        similarity * 100,
        2
    )


# ==========================================
# SKILL EXTRACTION
# ==========================================

SKILLS = [
    "python",
    "java",
    "c++",
    "sql",
    "aws",
    "docker",
    "kubernetes",
    "machine learning",
    "deep learning",
    "tensorflow",
    "pytorch",
    "langchain",
    "llm",
    "generative ai",
    "nlp",
    "data science",
    "react",
    "nodejs",
    "mongodb"
]


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in SKILLS:

        if skill in text:
            found.append(skill)

    return found


# ==========================================
# STREAMLIT UI
# ==========================================

st.set_page_config(
    page_title="AI Resume Screener",
    layout="wide"
)

st.title(
    "🤖 AI Resume Screener & JD Matcher"
)

st.write(
    "Upload Resume and Paste Job Description"
)

uploaded_resume = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

jd_text = st.text_area(
    "Paste Job Description"
)

# ==========================================
# PROCESS
# ==========================================

if st.button("Analyze"):

    if uploaded_resume and jd_text:

        with st.spinner(
            "Analyzing Resume..."
        ):

            resume_text = extract_text(
                uploaded_resume
            )

            score = calculate_match_score(
                resume_text,
                jd_text
            )

            resume_skills = extract_skills(
                resume_text
            )

            jd_skills = extract_skills(
                jd_text
            )

            missing_skills = list(
                set(jd_skills)
                - set(resume_skills)
            )

        # ==========================
        # SCORE
        # ==========================

        st.subheader(
            "Match Score"
        )

        st.metric(
            "Resume Match %",
            f"{score}%"
        )

        # ==========================
        # SKILLS
        # ==========================

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Resume Skills"
            )

            st.write(
                resume_skills
            )

        with col2:

            st.subheader(
                "JD Skills"
            )

            st.write(
                jd_skills
            )

        # ==========================
        # GAP ANALYSIS
        # ==========================

        st.subheader(
            "Missing Skills"
        )

        if missing_skills:

            for skill in missing_skills:
                st.warning(skill)

        else:
            st.success(
                "No Skill Gaps Found"
            )

        # ==========================
        # RECOMMENDATION
        # ==========================

        st.subheader(
            "Recommendation"
        )

        if score >= 85:
            st.success(
                "Highly Suitable Candidate"
            )

        elif score >= 70:
            st.info(
                "Potential Candidate"
            )

        else:
            st.error(
                "Low Match"
            )

    else:

        st.warning(
            "Upload Resume and JD"
        )
