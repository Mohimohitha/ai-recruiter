"""
rank.py
Produces the top-100 submission CSV from cleaned_features.csv.
Timed step: must run in <=5 min, <=16GB RAM, CPU-only, no network.

Run:
    python precompute.py --candidates ./candidates.jsonl --out ./cleaned_features.csv
    python rank.py --features ./cleaned_features.csv --out ./mohithayadav963_2241.csv
"""

import argparse
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Enforce strict offline operations for stage container compliance
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

JOB_CHUNK_SEP = " <<<JOB>>> "
MAX_GATED_POOL = 1500         # Hard cap on candidates processed via embedding layer
MAX_CHUNKS_PER_CANDIDATE = 7  # Summary description block plus up to 6 distinct past roles

JD_QUERY = (
    "Senior AI Engineer Founding Team. Production experience with embeddings-based retrieval systems, "
    "sentence-transformers, vector databases, hybrid search infrastructure, Pinecone, Qdrant, Milvus, FAISS. "
    "Strong Python software engineering backend systems. Designing evaluation frameworks for ranking systems, "
    "NDCG, MRR, MAP, offline-to-online correlation, A/B testing inference optimization."
)


def cos_sim_batch(mat, vec):
    """Computes high-speed batched matrix cosine similarity against a single target vector."""
    mat = np.atleast_2d(mat)  # Protective wrapper preventing single-chunk vector dimension folding
    vec_norm = np.linalg.norm(vec)
    norms = np.linalg.norm(mat, axis=1)
    norms = np.where(norms == 0, 1e-9, norms)
    return (mat @ vec) / (norms * vec_norm)


def build_reasoning(row):
    """Generates a highly contextualized, fact-grounded justification summary string."""
    title = row["current_title"]
    yoe = row["years_of_experience"]
    skills_matched = row["matched_must_have_skills"]
    resp = int(row["recruiter_response_rate"] * 100)
    notice = row["notice_period_days"]

    if notice <= 30:
        notice_clause = f"a fast {notice}-day notice period"
    elif notice >= 90:
        notice_clause = f"a long {notice}-day notice period"
    else:
        notice_clause = f"a {notice}-day notice period"

    has_skill_evidence = bool(skills_matched) and str(skills_matched) != "nan" and str(skills_matched).strip() != ""

    if row["domain_relevant"] == 0:
        base = (
            f"Backfill candidate: {title}, {yoe} YOE. Did not clear the domain-relevance gate "
            f"on skills, title, or career-history language -- included only to round out the "
            f"top 100; likely below the real cutoff."
        )
    elif row["skills_score"] > 70:
        evidence = skills_matched if has_skill_evidence else "career-history language directly matches the role's core function (no must-have skill explicitly tagged)"
        base = f"Strong fit: {title}, {yoe} YOE. Direct evidence on the JD's core asks: {evidence}."
    elif row["skills_score"] > 40:
        evidence = skills_matched if has_skill_evidence else "career-history language is directionally aligned with the role"
        base = f"Plausible fit: {title}, {yoe} YOE. {evidence}, but weaker or less explicit than a top-tier match."
    else:
        base = f"Adjacent fit: {title}, {yoe} YOE. Weak direct signal against the JD's stated must-haves."

    concerns = []
    if row["job_hopper_flag"] == 1:
        concerns.append(
            f"tenure pattern is short (avg {row['avg_tenure_months']} mo across {int(row['num_jobs'])} roles) "
            f"-- worth probing for title-chasing"
        )
    if row["noncoding_recent_flag"] == 1:
        concerns.append("recent title suggests a possible drift away from hands-on coding")
    if resp < 40:
        concerns.append(f"low platform engagement ({resp}% response rate) -- confirm availability before investing recruiter time")

    tail = f" Carries {notice_clause}."
    if concerns:
        tail += " Concern: " + "; ".join(concerns) + "."
    elif resp >= 70:
        tail += " Strong platform responsiveness."

    return base + tail


def main():
    parser = argparse.ArgumentParser(description="Advanced Candidate Ranking Engine")
    parser.add_argument("--features", required=True, help="Path to input precomputed features CSV")
    parser.add_argument("--out", required=True, help="Path to output ranked submission CSV")
    args = parser.parse_args()

    print("Loading precomputed feature dataset...")
    base_df = pd.read_csv(args.features)
    base_df["matched_must_have_skills"] = base_df["matched_must_have_skills"].fillna("")

    gated_pool = base_df[base_df["domain_relevant"] == 1].copy().reset_index(drop=True)
    backfill_pool = base_df[base_df["domain_relevant"] == 0].copy().reset_index(drop=True)
    print(f"{len(gated_pool)} domain-relevant, {len(backfill_pool)} backfill candidates.")

    if len(gated_pool) > 2000:
        print(f"Capping gated pool to top {MAX_GATED_POOL} by structured signal before embedding...")
        gated_pool["fast_filter_score"] = (
            (gated_pool["structured_skill_months"] * 1.5)
            + (gated_pool["nice_to_have_count"] * 8)
            + (gated_pool["years_of_experience"] * 5)
        )
        gated_pool = gated_pool.sort_values("fast_filter_score", ascending=False).reset_index(drop=True)
        gated_pool = gated_pool.head(MAX_GATED_POOL).copy()

    # --- Model load (offline-safe verification) ---
    print("Loading local embedding model...")
    model_cache_path = "./models/all-MiniLM-L6-v2"
    if not os.path.exists(model_cache_path):
        print(f"Warning: local cache {model_cache_path} not found -- falling back to hub lookup ID.")
        model_cache_path = "all-MiniLM-L6-v2"
    model = SentenceTransformer(model_cache_path)

    jd_embedding = model.encode(JD_QUERY, convert_to_numpy=True)

    # --- Highly optimized batched vector sequence encoding ---
    if len(gated_pool) > 0:
        flat_chunks, owner_idx = [], []
        for i, row in gated_pool.iterrows():
            chunks = [str(row["summary_text"])]
            if pd.notna(row["job_chunks_text"]) and str(row["job_chunks_text"]).strip():
                chunks.extend(str(row["job_chunks_text"]).split(JOB_CHUNK_SEP))
            chunks = [c.strip() for c in chunks if c.strip()][:MAX_CHUNKS_PER_CANDIDATE]
            for c in chunks:
                flat_chunks.append(c)
                owner_idx.append(i)

        print(f"Batch-encoding {len(flat_chunks)} chunks across {len(gated_pool)} candidates...")
        # Progress tracking bars disabled to clear output noise buffer streams
        chunk_embeddings = model.encode(flat_chunks, batch_size=256, show_progress_bar=False, convert_to_numpy=True)
        chunk_sims = cos_sim_batch(chunk_embeddings, jd_embedding)

        sim_df = pd.DataFrame({"owner": owner_idx, "sim": chunk_sims})
        best_sim = sim_df.groupby("owner")["sim"].max().reindex(range(len(gated_pool)), fill_value=0.0).values
        gated_pool["semantic_score"] = np.clip(best_sim * 100, 0, 100)
    else:
        gated_pool["semantic_score"] = 0.0

    # Non-relevant entries bypass embedding calculation tracks completely to preserve compute runtime
    backfill_pool["semantic_score"] = 0.0

    eval_df = pd.concat([gated_pool, backfill_pool], ignore_index=True).drop_duplicates(
        subset=["candidate_id"]
    ).reset_index(drop=True)

    # --- Multi-Signal Weighted Formula Matrix Engine ---
    eval_df["structured_skills_score"] = np.clip((eval_df["structured_skill_months"] / 24) * 50, 0, 50) + (
        eval_df["nice_to_have_count"] * 10
    )
    eval_df["structured_skills_score"] = np.clip(eval_df["structured_skills_score"], 0, 100)
    eval_df["skills_score"] = (eval_df["semantic_score"] * 0.60) + (eval_df["structured_skills_score"] * 0.40)

    eval_df["exp_score"] = np.where(
        (eval_df["years_of_experience"] >= 6) & (eval_df["years_of_experience"] <= 8), 100,
        np.where((eval_df["years_of_experience"] >= 5) & (eval_df["years_of_experience"] <= 9), 80, 40),
    )
    eval_df["exp_score"] = np.where(eval_df["job_hopper_flag"] == 1, eval_df["exp_score"] * 0.5, eval_df["exp_score"])
    eval_df["exp_score"] = np.where(eval_df["noncoding_recent_flag"] == 1, eval_df["exp_score"] * 0.4, eval_df["exp_score"])

    eval_df["resp_score"] = eval_df["recruiter_response_rate"] * 100
    eval_df["interview_score"] = eval_df["interview_completion_rate"] * 100
    eval_df["github_modifier"] = np.where(eval_df["github_activity_score"] > -1, eval_df["github_activity_score"], 30)
    eval_df["signals_score"] = (eval_df["github_modifier"] * 0.4) + (eval_df["resp_score"] * 0.4) + (eval_df["interview_score"] * 0.2)

    eval_df["notice_multiplier"] = np.where(
        eval_df["notice_period_days"] <= 30, 1.2,
        np.where(eval_df["notice_period_days"] >= 90, 0.7, 1.0),
    )

    eval_df["total_score"] = (
        (eval_df["skills_score"] * 0.55) + (eval_df["exp_score"] * 0.25) + (eval_df["signals_score"] * 0.20)
    ) * eval_df["notice_multiplier"]
    eval_df["total_score"] = np.where(eval_df["domain_relevant"] == 0, eval_df["total_score"] * 0.3, eval_df["total_score"])

    # Monotonic sorting resolution applied handling tiebreaks via candidate_id mapping values
    eval_df = eval_df.sort_values(by=["total_score", "candidate_id"], ascending=[False, True]).reset_index(drop=True)

    if len(eval_df) < 100:
        raise ValueError(f"Data pool error. Only {len(eval_df)} candidates available.")

    top_100 = eval_df.head(100).copy()
    top_100["rank"] = range(1, 101)
    top_100["reasoning"] = [build_reasoning(row) for _, row in top_100.iterrows()]

    final_submission = top_100[["candidate_id", "rank", "total_score", "reasoning"]].rename(columns={"total_score": "score"})

    # Hard-coded assertions confirming formatting matrix parameters remain clean before file write
    assert len(final_submission) == 100, f"Row count error: {len(final_submission)}"
    assert final_submission["candidate_id"].nunique() == 100, "Duplicate records found."
    assert list(final_submission["rank"]) == list(range(1, 101)), "Rank sequence broken."
    assert final_submission["score"].is_monotonic_decreasing, "Monotonic score ranking broken."

    final_submission.to_csv(args.out, index=False)
    print(f"Ranking strategy executed successfully. Output written to: {args.out}")


if __name__ == "__main__":
    main()