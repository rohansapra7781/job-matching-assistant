import faiss
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from src.matcher import find_matching_jobs

st.set_page_config(page_title="Job Matching Assistant", layout="centered")

@st.cache_resource
def load_assets():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("data/jobs.index")
    df = pd.read_parquet("data/jobs_cleaned.parquet")
    return model, index, df

st.title("Job Matching Assistant")
st.write("Paste your skills or resume text below to find the top 5 most relevant jobs.")

model, index, df = load_assets()

profile_text = st.text_area(
    "Candidate Skills / Resume Text",
    height=200,
    placeholder="e.g., Python, SQL, Pandas, Scikit-learn, FastAPI, Docker, LangChain, built RAG pipelines...",
)

if st.button("Find Matches", type="primary"):
    if not profile_text.strip():
        st.warning("Please paste some skills or resume text first.")
    else:
        with st.spinner("Searching 15,000 jobs..."):
            matches = find_matching_jobs(profile_text, model, index, df, top_k=5)

        st.subheader("Top 5 Matches")
        for rank, job in enumerate(matches, start=1):
            with st.container(border=True):
                st.markdown(f"### {rank}. {job['title']}")
                st.write(f"**Location:** {job['location']}")

                col1, col2, col3 = st.columns(3)
                col1.metric("Final Score", f"{job['final_score']:.2f}")
                col2.metric("Semantic Sim", f"{job['similarity_score']:.2f}")
                col3.metric("Skill Match", f"{job['skill_score']:.0%}")

                skills_display = (
                    ", ".join(job["overlapping_skills"])
                    if job["overlapping_skills"]
                    else "None detected"
                )
                st.write(f"**Overlapping Skills:** {skills_display}")

st.divider()
st.caption(
    "Limitations: Results depend on the quality and coverage of the underlying LinkedIn dataset (15,000-row sample), "
    "and the app does not currently learn from user feedback."
)
