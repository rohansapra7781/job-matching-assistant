# Job Matching Assistant

A semantic job recommender that matches a candidate's skills or resume text to the top 5 most relevant job postings from a 15,000-row sample of real LinkedIn postings. It combines dense vector search (**`all-MiniLM-L6-v2` + FAISS**) with a **skill-overlap re-ranking layer**, deployed on **Streamlit Community Cloud**.

## Key Features

- **Semantic Vector Search:** Encodes job postings and candidate profiles into 384-dimensional normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` and retrieves top candidates via **FAISS (`IndexFlatIP`)** cosine similarity.
- **Hybrid Skill-Overlap Re-ranking:** Pulls a wider candidate pool (`top 20`) from FAISS and re-ranks using a weighted hybrid score combining semantic similarity (`0.85`) and smoothed skill overlap (`0.15`).
- **Transparent Match Breakdown:** Displays each matched job's **Title**, **Location**, **Final Score**, **Semantic Similarity**, **Skill Match %**, and **Overlapping Skills**.
- **Fast Startup:** Precomputed Parquet dataset (`30.04 MB`) and FAISS index (`21.97 MB`) are committed directly and cached via `@st.cache_resource` for quick loading on Streamlit Community Cloud.

## Architecture & Pipeline

```text
Raw Kaggle CSV (postings.csv, 124k+ rows)
        │
        ▼  [src/preprocess.py]
Clean text, deduplicate, sample 15,000 rows,
extract required_skills via precompiled boundary-safe regex
        │
        ▼
data/jobs_cleaned.parquet (30.04 MB)
        │
        ▼  [src/build_index.py]
Combine title + skills + description → all-MiniLM-L6-v2 (384-D, L2-normalized)
→ FAISS IndexFlatIP (cosine similarity)
        │
        ▼
data/jobs.index (21.97 MB)
        │
        ▼  [src/matcher.py + app.py]
User input → Encode → FAISS retrieves Top 20 pool
→ Re-rank: (0.85 × semantic_score) + (0.15 × smoothed_skill_ratio)
→ Display Top 5 in Streamlit UI
```

## Evaluation (10 Sample Profiles)

Evaluated across 10 diverse candidate profiles (Data Analyst, ML Engineer, Python Backend, Frontend, DevOps/Cloud, Data Engineer, Java, Full Stack, Project Manager, QA/Automation) using **Average Precision@5**:

| Approach | Semantic Weight | Skill Weight | Skill Ratio Formula | Avg Precision@5 |
| :--- | :---: | :---: | :--- | :---: |
| Semantic Only | `1.00` | `0.00` | — | **0.700** |
| Initial Hybrid | `0.70` | `0.30` | `len(matched) / len(req_skills)` | `0.660` |
| **Tuned Hybrid (Deployed)** | **`0.85`** | **`0.15`** | `len(matched) / max(len(req_skills), 3)` | **0.700** |

### Key Finding
The initial hybrid formula underperformed (`0.660`) because sparse postings with only 1–2 extracted skills received an inflated `100%` skill match and outranked more relevant roles. Smoothing the denominator with `max(len(req_skills), 3)` and rebalancing weights to `0.85 / 0.15` restored **ML Engineer** (`4/5 → 5/5`) and **Java Software Engineer** (`4/5 → 5/5`) while preserving the **Data Engineer** gain (`1/5 → 3/5`).

## Project Structure

```text
job-matching-assistant/
├── data/
│   ├── jobs_cleaned.parquet     # Cleaned 15,000-row sample (30.04 MB)
│   └── jobs.index               # Precomputed FAISS IndexFlatIP (21.97 MB)
├── src/
│   ├── preprocess.py            # Pandas cleaning, sampling & skill extraction
│   ├── build_index.py           # Embedding generation & FAISS index builder
│   └── matcher.py               # Retrieval, skill-overlap scoring & re-ranking
├── evaluation/
│   └── eval_profiles.py         # 10-profile Precision@5 evaluation script
├── app.py                       # Streamlit web interface
├── requirements.txt
└── README.md
```

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/rohansapra7781/job-matching-assistant.git](https://github.com/rohansapra7781/job-matching-assistant.git)
   cd job-matching-assistant
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

4. **(Optional) Re-run the evaluation script**
   ```bash
   python evaluation/eval_profiles.py
   ```

## Dataset

- Source: [LinkedIn Job Postings (2023 - 2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) on Kaggle.
- This repository includes a cleaned, deduplicated **15,000-row sample** (`data/jobs_cleaned.parquet`) and its precomputed FAISS index to stay within GitHub and Streamlit Community Cloud storage limits.
- Please review the original dataset's license on Kaggle before reusing the raw data.

## Limitations & Future Improvements

- **Dataset coverage:** Match quality depends on the quality and coverage of the 15,000-row LinkedIn sample.
- **Keyword extraction:** Skills are extracted using a curated keyword list with boundary-safe regex (`(?<!\w)...(?!\w)`), so spacing variations (e.g., `"PowerBi"` vs. `"power bi"`) are not matched automatically yet.
- **No feedback loop:** The app does not currently learn from user clicks or relevance feedback.
- **Planned:** Add optional LLM-generated match explanations via the OpenAI API (with a deterministic fallback), skill alias normalization, and BM25 + dense hybrid retrieval.
