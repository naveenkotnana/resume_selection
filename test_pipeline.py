"""
End-to-End Pipeline Verification Test
"""

import os
import json
from src.model import ResumeClassifierPipeline
from src.ranker import ResumeRanker
from src.preprocessor import extract_text_from_file

def test_pipeline():
    base_dir = os.path.dirname(__file__)
    model_dir = os.path.join(base_dir, "models")
    
    # 1. Load pipeline
    pipeline = ResumeClassifierPipeline()
    pipeline.load(model_dir)
    print("Loaded trained model. Categories:", pipeline.categories_)
    
    # 2. Load sample JD
    with open(os.path.join(base_dir, "data", "sample_job_descriptions.json")) as f:
        jds = json.load(f)
        
    ds_jd = jds["Data Scientist - NLP & Machine Learning"]
    print("\nTesting with Job Description:", ds_jd["title"])
    
    # 3. Load sample resumes
    test_resume_dir = os.path.join(base_dir, "data", "test_resumes")
    resume_files = os.listdir(test_resume_dir)
    
    resume_docs = []
    for fname in sorted(resume_files):
        fpath = os.path.join(test_resume_dir, fname)
        with open(fpath, "rb") as f:
            text = extract_text_from_file(f.read(), fname)
            resume_docs.append({"filename": fname, "text": text})
            
    print(f"Loaded {len(resume_docs)} test resume files.")
    
    # 4. Rank candidates
    ranker = ResumeRanker(classifier=pipeline)
    ranked_df = ranker.batch_rank(
        resumes=resume_docs,
        job_description=ds_jd["description"],
        required_skills=ds_jd["required_skills"],
        target_category=ds_jd["category"],
        shortlist_threshold=70.0,
        review_threshold=50.0
    )
    
    print("\n" + "=" * 80)
    print("BATCH CANDIDATE SHORTLISTING LEADERBOARD")
    print("=" * 80)
    print(ranked_df[["Candidate Name", "Predicted Domain", "Match Score (%)", "Status", "Matched Skills"]].to_string())
    print("=" * 80)

if __name__ == "__main__":
    test_pipeline()
