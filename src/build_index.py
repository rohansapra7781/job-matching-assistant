import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

def build_index(
    parquet_path: str = "data/jobs_cleaned.parquet",
    index_path: str = "data/jobs.index",
) -> None:
    print("Loading cleaned dataset...")
    df = pd.read_parquet(parquet_path)

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Combine key text fields so the embedding captures role + skills + context
    texts = (
        df["title"].astype(str)
        + ". Skills: "
        + df["required_skills"].astype(str)
        + ". "
        + df["description"].astype(str)
    ).tolist()

    print(f"Encoding {len(texts)} job postings...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")  # FAISS expects float32

    dim = embeddings.shape[1]  # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = Cosine similarity
    index.add(embeddings)

    faiss.write_index(index, index_path)
    print(f"Saved FAISS index with {index.ntotal} vectors (dim={dim}) to {index_path}")

if __name__ == "__main__":
    build_index()
