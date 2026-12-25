import re
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

def parse_skills(skill_str: str) -> set[str]:
    return {s.strip().lower() for s in re.split(r"[,;|]", str(skill_str)) if s.strip()}

def find_matching_jobs(
    profile_text: str,
    model: SentenceTransformer,
    index: faiss.Index,
    df: pd.DataFrame,
    top_k: int = 5,
    candidate_pool: int = 20,
    semantic_weight: float = 0.85,
    skill_weight: float = 0.15,
) -> list[dict]:
    # Encode candidate profile into the same normalized 384-D space
    query_vec = model.encode([profile_text], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_vec, candidate_pool)

    profile_lower = profile_text.lower()
    results = []

    for sim_score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        row = df.iloc[idx]
        req_skills = parse_skills(row["required_skills"])

        # Boundary-safe match so "r" doesn't match "react" and "c++" still works
        matched_skills = [
            skill for skill in req_skills
            if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", profile_lower)
        ]

        # Smooth denominator so postings with only 1-2 extracted skills don't get an inflated 100% boost
        skill_ratio = len(matched_skills) / max(len(req_skills), 3) if req_skills else 0.0
        final_score = (semantic_weight * float(sim_score)) + (skill_weight * skill_ratio)

        results.append({
            "title": row["title"],
            "location": row["location"],
            "similarity_score": round(float(sim_score), 3),
            "skill_score": round(skill_ratio, 3),
            "final_score": round(final_score, 3),
            "overlapping_skills": sorted(matched_skills),
        })

    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results[:top_k]
