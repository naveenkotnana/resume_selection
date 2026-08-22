"""
Automated Candidate Shortlisting, TF-IDF Cosine Similarity Ranking, and Skill Gap Analysis.
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd

from src.preprocessor import clean_text, extract_skills, extract_contact_info
from src.model import ResumeClassifierPipeline, TFIDFVectorizer, compute_cosine_similarity

class ResumeRanker:
    def __init__(self, classifier: ResumeClassifierPipeline = None):
        self.classifier = classifier

    def score_candidate(
        self,
        resume_text: str,
        job_description: str,
        required_skills: List[str] = None,
        target_category: str = None,
        weights: Dict[str, float] = None,
        shortlist_threshold: float = 70.0,
        review_threshold: float = 50.0
    ) -> Dict[str, Any]:
        """
        Evaluates a single candidate resume against a job description.
        Returns match score, category prediction, skill gap analysis, and shortlisting recommendation.
        """
        if weights is None:
            weights = {"cosine_sim": 0.50, "skill_match": 0.35, "category_match": 0.15}
            
        cleaned_resume = clean_text(resume_text)
        cleaned_jd = clean_text(job_description)
        
        # 1. TF-IDF Cosine Similarity
        local_vec = TFIDFVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        vectors = local_vec.fit_transform([cleaned_jd, cleaned_resume])
        cos_sim = compute_cosine_similarity(vectors[0], vectors[1])
        sim_percentage = cos_sim * 100.0
        
        # 2. Skill Extraction & Gap Analysis
        resume_skills = extract_skills(resume_text, custom_skills=required_skills)
        resume_skills_lower = {s.lower() for s in resume_skills}
        
        if required_skills and len(required_skills) > 0:
            target_skills = [s.strip() for s in required_skills if s.strip()]
        else:
            # Extract skills automatically from JD if not explicitly provided
            target_skills = extract_skills(job_description)
            
        matched_skills = [s for s in target_skills if s.lower() in resume_skills_lower]
        missing_skills = [s for s in target_skills if s.lower() not in resume_skills_lower]
        
        if len(target_skills) > 0:
            skill_score = (len(matched_skills) / len(target_skills)) * 100.0
        else:
            skill_score = sim_percentage  # Fallback if no specific skills detected
            
        # 3. Category Prediction & Alignment
        category_prediction = None
        category_score = 50.0
        
        if self.classifier and self.classifier.is_trained:
            try:
                pred = self.classifier.predict(resume_text)
                category_prediction = pred["predicted_category"]
                category_confidence = pred["confidence"] * 100.0
                
                if target_category:
                    if pred["predicted_category"].lower() == target_category.lower():
                        category_score = 100.0
                    else:
                        target_prob = pred["category_probabilities"].get(target_category, 0.0)
                        category_score = target_prob * 100.0
                else:
                    category_score = category_confidence
            except Exception:
                category_score = 50.0
                
        # 4. Composite Match Score Calculation
        composite_score = (
            (weights["cosine_sim"] * sim_percentage) +
            (weights["skill_match"] * skill_score) +
            (weights["category_match"] * category_score)
        )
        composite_score = min(100.0, max(0.0, composite_score))
        
        # 5. Automated Shortlisting Recommendation
        if composite_score >= shortlist_threshold:
            status = "Shortlisted"
            badge_color = "green"
            recommendation = "Strong candidate. Highly recommended for technical interview round."
        elif composite_score >= review_threshold:
            status = "Under Review"
            badge_color = "orange"
            recommendation = "Moderate match. Review portfolio and assess specific missing skill gaps."
        else:
            status = "Rejected"
            badge_color = "red"
            recommendation = "Low alignment with requirements. Keep on file for future opportunities."
            
        contact_info = extract_contact_info(resume_text)
        
        return {
            "name": contact_info["name"],
            "email": contact_info["email"],
            "phone": contact_info["phone"],
            "composite_score": round(composite_score, 2),
            "cosine_similarity": round(sim_percentage, 2),
            "skill_score": round(skill_score, 2),
            "category_score": round(category_score, 2),
            "predicted_category": category_prediction,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "all_resume_skills": resume_skills,
            "status": status,
            "badge_color": badge_color,
            "recommendation": recommendation
        }

    def batch_rank(
        self,
        resumes: List[Dict[str, Any]],
        job_description: str,
        required_skills: List[str] = None,
        target_category: str = None,
        shortlist_threshold: float = 70.0,
        review_threshold: float = 50.0
    ) -> pd.DataFrame:
        """
        Ranks multiple resumes against a job description, returns a structured sorted DataFrame.
        resumes: List of dicts with keys 'filename', 'text'
        """
        results = []
        for item in resumes:
            filename = item.get("filename", "Unknown")
            raw_text = item.get("text", "")
            
            score_data = self.score_candidate(
                resume_text=raw_text,
                job_description=job_description,
                required_skills=required_skills,
                target_category=target_category,
                shortlist_threshold=shortlist_threshold,
                review_threshold=review_threshold
            )
            
            results.append({
                "Filename": filename,
                "Candidate Name": score_data["name"],
                "Email": score_data["email"],
                "Phone": score_data["phone"],
                "Predicted Domain": score_data["predicted_category"] or "N/A",
                "Match Score (%)": score_data["composite_score"],
                "TF-IDF Similarity (%)": score_data["cosine_similarity"],
                "Skill Match (%)": score_data["skill_score"],
                "Matched Skills": ", ".join(score_data["matched_skills"]) if score_data["matched_skills"] else "None",
                "Missing Skills": ", ".join(score_data["missing_skills"]) if score_data["missing_skills"] else "None",
                "Status": score_data["status"],
                "Recommendation": score_data["recommendation"]
            })
            
        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)
            df.index = df.index + 1
            df.index.name = "Rank"
        return df
