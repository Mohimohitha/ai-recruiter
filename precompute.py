"""
precompute.py
Builds cleaned_features.csv from candidates.jsonl. Not timed by the 5-minute
ranking budget -- purely regex and pandas operations to clean the data pool.
"""

import argparse
import json
import re
import pandas as pd

# Traditional outsourcing and IT service firms explicitly flagged for exclusion
SERVICE_COMPANIES = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}

# Explicit technical focus areas checked against the structured skills array
MUST_HAVE_SKILL_TERMS = [
    "sentence-transformer", "sentence transformer", "openai embedding", "bge", "e5",
    "embedding", "vector database", "vector db", "pinecone", "weaviate", "qdrant",
    "milvus", "opensearch", "elasticsearch", "faiss", "hybrid search",
    "ndcg", "mrr", "map", "a/b test", "ab test", "learning to rank", "ltr",
    "information retrieval", "ranking", "recommendation system", "nlp",
    "natural language processing", "python",
]

# Secondary technical keywords tracking candidate depth
NICE_TO_HAVE_SKILL_TERMS = [
    "lora", "qlora", "peft", "fine-tun", "distributed system",
    "inference optimization", "open source",
]

# Anchored phrase matching for free text (generic "search engine" removed due to SEO ambiguity)
ANCHORED_TEXT_PATTERN = re.compile(
    r"\b(?:machine learning|deep learning|artificial intelligence|"
    r"natural language processing|nlp|llm|large language model|rag|"
    r"information retrieval|recommendation system|recommender system|"
    r"ranking model|ranking system|vector database|"
    r"embedding model|embeddings|neural network|ai engineer|ml engineer|"
    r"data scientist|applied scientist|research engineer|hybrid search|"
    r"semantic search|ai|ml)\b",
    re.IGNORECASE,
)

# Strict profile title tracking pattern to isolate core machine learning professionals
ANCHORED_TITLE_PATTERN = re.compile(
    r"\b(?:ai|ml|machine learning|nlp|data scien|recsys|embeddings|retrieval|"
    r"research engineer|applied scientist|information retrieval)\b",
    re.IGNORECASE,
)

# Pattern to isolate candidates who transitioned to long-term administrative roles
NONCODING_TITLE_PATTERN = re.compile(r"\b(architect|director|vp|head of)\b", re.IGNORECASE)

# Safety net: Explicitly isolate non-fit titles to prevent accidental keyword overlap overrides
NEGATIVE_TITLE_PATTERN = re.compile(
    r"\b(marketing|sales|human resources|hr manager|hr business partner|"
    r"graphic design|civil engineer|mechanical engineer|content writer|"
    r"business analyst|accountant|recruiter|talent acquisition)\b",
    re.IGNORECASE,
)

JOB_CHUNK_SEP = " <<<JOB>>> "


def matched_must_have_skills(skills):
    """
    Returns (skill_name, duration_months, matched_term) for structured skills.
    Preserves original name case while tracking the lowercase term to prevent case-bypass leaks.
    """
    hits = []
    for sk in skills:
        name = (sk.get("name") or "").lower()
        for term in MUST_HAVE_SKILL_TERMS:
            if term in name:
                hits.append((sk.get("name"), sk.get("duration_months", 0), term))
                break
    return hits


def matched_nice_to_have_count(skills):
    """Counts matching nice-to-have engineering tools within a profile's skill array."""
    count = 0
    for sk in skills:
        name = (sk.get("name") or "").lower()
        if any(term in name for term in NICE_TO_HAVE_SKILL_TERMS):
            count += 1
    return count


def is_honeypot(profile, history, skills):
    """Identifies and drops mathematically impossible profiles or anomalous timeline data points."""
    for sk in skills:
        if sk.get("proficiency") in ("expert", "advanced") and sk.get("duration_months", 0) == 0:
            return True
    total_exp_months = profile["years_of_experience"] * 12
    for job in history:
        if job.get("duration_months", 0) > total_exp_months + 2:
            return True
    return False


def is_service_only(history):
    """Checks if a candidate's entire career history is bounded within outsourcing environments."""
    companies = [job["company"].lower() for job in history]
    return len(companies) > 0 and all(
        any(firm in comp for firm in SERVICE_COMPANIES) for comp in companies
    )


def main():
    parser = argparse.ArgumentParser(description="Redrob Challenge Precomputation Engine")
    parser.add_argument("--candidates", required=True, help="Path to input candidates jsonl pool")
    parser.add_argument("--out", required=True, help="Path to write the features CSV output")
    args = parser.parse_args()

    processed = []
    with open(args.candidates, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            profile = c["profile"]
            history = c["career_history"]
            signals = c["redrob_signals"]
            skills = c.get("skills", [])

            # Apply structural baseline rules to enforce domain filtering boundaries
            if is_honeypot(profile, history, skills) or is_service_only(history) or profile["years_of_experience"] < 4:
                continue

            must_have_hits = matched_must_have_skills(skills)
            nice_to_have_count = matched_nice_to_have_count(skills)

            # Package unstructured biography strings and job contexts into standardized text chunks
            summary_text = f"{profile.get('headline','')}. {profile.get('summary','')}"
            job_chunks = [
                f"{job.get('title','')} at {job.get('company','')}: {job.get('description','')}"
                for job in history
            ]
            job_chunks_text = JOB_CHUNK_SEP.join(job_chunks)

            current_title = profile.get("current_title", "")

            # Check lowercase matched term variable explicitly to isolate bare Python-only profiles
            has_genuine_ai_skill = any(term != "python" for _, _, term in must_have_hits)

            free_text_hit = bool(ANCHORED_TEXT_PATTERN.search(summary_text)) or any(
                ANCHORED_TEXT_PATTERN.search(chunk) for chunk in job_chunks
            )
            title_hit = bool(ANCHORED_TITLE_PATTERN.search(current_title)) or any(
                ANCHORED_TITLE_PATTERN.search(job.get("title", "")) for job in history
            )
            looks_unrelated = bool(NEGATIVE_TITLE_PATTERN.search(current_title))

            # Isolate domain relevance while ensuring explicit negative filters cannot be bypassed by text noise
            domain_relevant = (has_genuine_ai_skill or free_text_hit or title_hit) and not (
                looks_unrelated and not has_genuine_ai_skill
            )

            # Track career stability and detect job-hopping behaviors
            structured_skill_months = sum(d for _, d, _ in must_have_hits)
            num_jobs = len(history)
            total_months = sum(job.get("duration_months", 0) for job in history) or profile["years_of_experience"] * 12
            avg_tenure_months = total_months / num_jobs if num_jobs else total_months
            job_hopper_flag = num_jobs >= 3 and avg_tenure_months < 16

            # Evaluate recent non-coding management gaps (assumes standard descending chronological sorting)
            most_recent_job = history[0] if history else {}
            noncoding_recent_flag = bool(
                NONCODING_TITLE_PATTERN.search(current_title)
            ) and most_recent_job.get("duration_months", 0) > 18

            top_skills = sorted(must_have_hits, key=lambda x: -x[1])[:4]

            processed.append({
                "candidate_id": c["candidate_id"],
                "summary_text": summary_text,
                "job_chunks_text": job_chunks_text,
                "years_of_experience": profile["years_of_experience"],
                "current_title": current_title,
                "current_company": profile.get("current_company", ""),
                "notice_period_days": signals.get("notice_period_days", 30),
                "recruiter_response_rate": signals.get("recruiter_response_rate", 0),
                "github_activity_score": signals.get("github_activity_score", -1),
                "interview_completion_rate": signals.get("interview_completion_rate", 0),
                "domain_relevant": int(domain_relevant),
                "matched_must_have_skills": "; ".join(f"{n} ({d}mo)" for n, d, _ in top_skills),
                "structured_skill_months": structured_skill_months,
                "nice_to_have_count": nice_to_have_count,
                "num_jobs": num_jobs,
                "avg_tenure_months": round(avg_tenure_months, 1),
                "job_hopper_flag": int(job_hopper_flag),
                "noncoding_recent_flag": int(noncoding_recent_flag),
            })

    df = pd.DataFrame(processed)
    df.to_csv(args.out, index=False)
    print(f"Precompute complete. Total candidates exported: {len(df)} ({int(df['domain_relevant'].sum())} domain-relevant).")


if __name__ == "__main__":
    main()