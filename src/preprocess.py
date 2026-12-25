import re
import pandas as pd

# Curated skill list for reliable skill-overlap scoring
COMMON_SKILLS = [
    "python", "sql", "java", "javascript", "typescript", "c++", "c#", "go", "r",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "data science", "data analysis", "statistics",
    "excel", "power bi", "tableau", "spark", "hadoop", "airflow",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "html", "css", "rest api", "graphql", "git", "github", "docker", "kubernetes",
    "aws", "azure", "gcp", "linux", "ci/cd", "terraform",
    "postgresql", "mysql", "mongodb", "redis", "snowflake", "bigquery",
    "langchain", "langgraph", "rag", "llm", "generative ai", "openai", "faiss",
    "agile", "scrum", "project management", "communication", "leadership",
]

# Precompile regex patterns once (much faster than compiling per row)
SKILL_PATTERNS = {
    skill: re.compile(rf"(?<!\w){re.escape(skill)}(?!\w)")
    for skill in COMMON_SKILLS
}

def extract_skills(text: str) -> str:
    text_lower = text.lower()
    found = [skill for skill, pattern in SKILL_PATTERNS.items() if pattern.search(text_lower)]
    return ", ".join(found)

def clean_jobs(
    input_path: str = "data/postings.csv",
    output_path: str = "data/jobs_cleaned.parquet",
    sample_size: int = 15000,
) -> None:
    print("Loading postings.csv...")
    cols = ["title", "description", "location"]
    df = pd.read_csv(input_path, usecols=cols)
    print(f"Raw rows: {len(df)}")

    # Drop missing/empty descriptions and titles
    df = df.dropna(subset=["title", "description"])
    df["title"] = df["title"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["description"] != "")]

    # Drop duplicates
    df = df.drop_duplicates(subset=["title", "description"]).reset_index(drop=True)
    df["location"] = df["location"].fillna("Not specified").astype(str).str.strip()
    print(f"After cleaning & deduplicating: {len(df)}")

    # Sample down so FAISS index & parquet stay small for Streamlit Cloud
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"Sampled down to: {len(df)} rows")

    # Extract clean skills from descriptions
    print("Extracting skills from descriptions...")
    df["required_skills"] = df["description"].apply(extract_skills)

    # Save cleaned dataset
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to {output_path}")
    print("Sample row:")
    print(df[["title", "location", "required_skills"]].iloc[0])

if __name__ == "__main__":
    clean_jobs()
