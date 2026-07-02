**Overview**

This repository contains the source code for ranking candidates against the provided job description. The system is designed for high-precision, CPU-efficient candidate ranking within the specified compute constraints (5 minutes, 16 GB RAM).

**Setup Instructions**

**Environment:** Ensure you have Python 3.11+ installed.

**Dependencies:** Install required libraries

pip install -r requirements.txt

**Data Preparation:**
Ensure candidates.jsonl is present in the root directory.

**Execution**

To generate the submission CSV from the candidate pool, run the following command from the root directory:

Bashpython rank.py --candidates ./candidates.jsonl --out ./mohithayadav963_2241.csv

**MethodologyPipeline:** Pre-processing of candidate signals via precompute.py followed by semantic ranking in rank.py.

**Reasoning:** The pipeline generates candidate-specific reasoning by connecting JD requirements directly to profile-specific signals (years of experience, technical skills, and behavioral indicators). 

**Validation:** Automated format validation was performed using validate_submission.py to ensure compliance with the submission specification.  EnvironmentCompute: CPU-only, offline execution environment.Tools: Developed using Python, Pandas, and Sentence-Transformers.
