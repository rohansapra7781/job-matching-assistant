import sys
from pathlib import Path

# Allow importing from src/
sys.path.append(str(Path(__file__).resolve().parent.parent))

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from src.matcher import find_matching_jobs

# 10 sample profiles with expected relevant title keywords
TEST_PROFILES = [
    {
        "name": "Data Analyst",
        "text": "SQL, Excel, Power BI, Tableau, Python, Pandas, data analysis, dashboards, reporting",
        "relevant_keywords": ["data analyst", "business intelligence", "bi analyst", "analytics", "reporting analyst"],
    },
    {
        "name": "Machine Learning Engineer",
        "text": "Python, PyTorch, TensorFlow, scikit-learn, machine learning, deep learning, NLP, Docker, MLOps",
        "relevant_keywords": ["machine learning", "ml engineer", "ai engineer", "data scientist", "applied scientist"],
    },
    {
        "name": "Python Backend Developer",
        "text": "Python, FastAPI, Django, Flask, REST API, PostgreSQL, Docker, Redis, Git",
        "relevant_keywords": ["python", "backend", "back-end", "software engineer", "api"],
    },
    {
        "name": "Frontend Developer",
        "text": "JavaScript, TypeScript, React, HTML, CSS, Redux, responsive design, REST API",
        "relevant_keywords": ["frontend", "front-end", "front end", "react", "ui developer", "web developer"],
    },
    {
        "name": "DevOps / Cloud Engineer",
        "text": "AWS, Docker, Kubernetes, Terraform, CI/CD, Linux, Jenkins, monitoring, infrastructure",
        "relevant_keywords": ["devops", "cloud", "site reliability", "sre", "platform engineer", "infrastructure"],
    },
    {
        "name": "Data Engineer",
        "text": "SQL, Python, Spark, Airflow, Snowflake, BigQuery, ETL pipelines, AWS, data warehousing",
        "relevant_keywords": ["data engineer", "etl", "analytics engineer", "big data", "data platform"],
    },
    {
        "name": "Java Software Engineer",
        "text": "Java, Spring Boot, microservices, REST API, MySQL, Git, Agile, unit testing",
        "relevant_keywords": ["java", "software engineer", "software developer", "backend"],
    },
    {
        "name": "Full Stack Developer",
        "text": "JavaScript, Node.js, React, MongoDB, PostgreSQL, REST API, Git, Docker",
        "relevant_keywords": ["full stack", "full-stack", "fullstack", "software engineer", "web developer"],
    },
    {
        "name": "Project Manager",
        "text": "Agile, Scrum, project management, stakeholder communication, leadership, roadmaps, budgeting",
        "relevant_keywords": ["project manager", "program manager", "scrum master", "delivery manager"],
    },
    {
        "name": "QA / Automation Engineer",
        "text": "Python, Selenium, automated testing, CI/CD, SQL, API testing, Jira, Agile",
        "relevant_keywords": ["qa", "quality assurance", "test engineer", "automation", "sdet"],
    },
]

def is_relevant(title: str, keywords: list[str]) -> bool:
    title_lower = title.lower()
    return any(kw in title_lower for kw in keywords)

def evaluate_mode(
    name: str,
    model: SentenceTransformer,
    index: faiss.Index,
    df: pd.DataFrame,
    semantic_weight: float,
    skill_weight: float,
) -> float:
    scores = []
    print(f"\n=== {name} (semantic={semantic_weight}, skill={skill_weight}) ===")
    for profile in TEST_PROFILES:
        matches = find_matching_jobs(
            profile_text=profile["text"],
            model=model,
            index=index,
            df=df,
            top_k=5,
            semantic_weight=semantic_weight,
            skill_weight=skill_weight,
        )
        relevant_count = sum(
            1 for job in matches if is_relevant(job["title"], profile["relevant_keywords"])
        )
        p_at_5 = relevant_count / 5.0
        scores.append(p_at_5)
        print(f"  {profile['name']:<26} -> {relevant_count}/5 relevant (P@5 = {p_at_5:.2f})")

    avg_p5 = sum(scores) / len(scores)
    print(f"  --> Average Precision@5: {avg_p5:.3f}")
    return avg_p5

if __name__ == "__main__":
    print("Loading model, FAISS index, and dataset...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("data/jobs.index")
    df = pd.read_parquet("data/jobs_cleaned.parquet")

    sem_avg = evaluate_mode("Semantic Only", model, index, df, semantic_weight=1.0, skill_weight=0.0)
    hyb_avg = evaluate_mode("Hybrid Ranking", model, index, df, semantic_weight=0.85, skill_weight=0.15)

    print("\n=== Summary ===")
    print(f"Semantic Only Avg P@5 : {sem_avg:.3f}")
    print(f"Hybrid Ranking Avg P@5: {hyb_avg:.3f}")
    