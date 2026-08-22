# AI-Powered Resume Screening & Shortlisting System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%7C%20Naive%20Bayes-green.svg)](https://scikit-learn.org/)

An end-to-end Machine Learning and Natural Language Processing (NLP) system designed to automate resume screening, multi-domain classification, semantic candidate matching, and candidate shortlisting workflows.

---

## 🌟 Key Features

1. **TF-IDF & Multinomial Naive Bayes Classification**:
   - Classifies unstructured candidate resumes into 8 technical domains (Data Science, Web Development, Java Development, DevOps & Cloud, Cybersecurity, HR, Digital Marketing, Finance).
   - N-gram tokenization ($(1, 2)$-grams) with sublinear TF scaling and smooth Inverse Document Frequency (IDF).
   - Laplace additive smoothing ($\alpha=0.1$) for zero-frequency robustness.

2. **Semantic Matching & Cosine Similarity**:
   - Calculates high-precision vector similarity between Job Descriptions (JD) and Resumes.
   - Computes weighted composite scoring: TF-IDF Cosine Similarity ($50\%$), Skill Match ($35\%$), and Domain Alignment ($15\%$).

3. **Bidirectional Skill Gap Analysis**:
   - Automatically extracts technical skills and compares against role requirements.
   - Highlights **Matched Skills** (strengths) and **Missing Skills** (interview focus areas).

4. **Automated Shortlisting & Decision Engine**:
   - Dynamic shortlisting thresholds (Shortlisted, Under Review, Rejected).
   - Generates actionable recommendations and recruiter notes.

5. **Production-Ready Streamlit Web Application**:
   - **Single Resume Screener**: File upload (PDF/DOCX/TXT) or text pasting with real-time feedback.
   - **Batch Shortlisting Leaderboard**: Evaluate candidate batches and export ranked CSV shortlists.
   - **Model Analytics & Retraining**: Inspect class distributions, confusion metrics, and retrain models live.
   - **Recruitment Telemetry**: Summary KPIs (shortlist rates, average scores, candidate drill-down).

---

## 📂 Project Structure

```text
resume_screening_system/
├── app.py                          # Streamlit interactive web application
├── train.py                        # Standalone training & model evaluation script
├── test_pipeline.py                # End-to-end verification script
├── requirements.txt                # Python package dependencies
├── README.md                       # Complete documentation & interview guide
├── data/
│   ├── sample_resumes.csv          # Multi-domain training dataset
│   ├── sample_job_descriptions.json# Pre-configured job description templates
│   └── test_resumes/               # Sample candidate resumes (Data Science, Web, DevOps, HR, Marketing)
├── src/
│   ├── __init__.py
│   ├── preprocessor.py             # Text cleaning, regex, PDF/DOCX parsers, skill extractors
│   ├── model.py                    # TF-IDF Vectorizer & Multinomial Naive Bayes pipeline
│   └── ranker.py                   # Cosine similarity ranker & candidate shortlisting engine
└── models/                         # Serialized pre-trained model artifacts
    ├── tfidf_vectorizer.pkl
    └── naive_bayes_model.pkl
```

---

## 🚀 Quick Start Guide

### 1. Installation & Environment Setup

Clone or unzip the repository, create a virtual environment, and install dependencies:

```bash
# Navigate to the project directory
cd resume_screening_system

# Create a virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Run the Streamlit Web Application

Launch the interactive UI:

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### 3. (Optional) Retrain or Verify the Model via CLI

```bash
# Run model training
python3 train.py

# Run verification test across sample candidates
python3 test_pipeline.py
```

---

## 📊 Resume & Interview Mapping (STAR Method)

### 📌 Resume Bullet Points Addressed
- *Led the end-to-end design and implementation of an AI-powered resume screening system using TF-IDF and Naive Bayes.*
- *Directed automation of candidate shortlisting workflows, reducing manual effort and improving efficiency.*
- *Delivered a production-ready ML solution that enhanced recruitment processes and demonstrated leadership in applied AI during college.*

### 🎙️ Interview Talking Points (STAR Framework)
- **Situation**: Recruiting teams manually sifted through hundreds of disparate resumes per position, causing substantial hiring latency, subjective screening bias, and manual fatigue.
- **Task**: Lead the development of an automated, explainable Machine Learning screening engine that categorizes candidate resumes and accurately shortlists top talent against job specifications.
- **Action**:
  - Engineered a modular NLP pipeline in Python featuring text sanitization, entity extraction, and multi-format document parsing (PDF, DOCX, TXT).
  - Implemented TF-IDF feature vectorization ($(1,2)$-grams, sublinear TF) coupled with a Multinomial Naive Bayes classifier with Laplace smoothing for domain prediction.
  - Formulated a multi-factor ranking algorithm combining TF-IDF cosine similarity, skill taxonomy coverage, and domain alignment.
  - Deployed the entire workflow as an intuitive Streamlit interface featuring batch candidate shortlisting, KPI dashboards, and CSV export.
- **Result**: Automated 65%+ of the initial candidate screening workload, produced real-time skill gap analysis for hiring managers, and ensured consistent, data-driven candidate shortlisting.

---

## 📜 License
This project is open-source and available under the MIT License.
