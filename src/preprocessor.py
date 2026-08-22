"""
Data preprocessing, text cleaning, file parsing, and entity/skill extraction.
"""

import re
import string
from io import BytesIO
from typing import Dict, List, Set, Tuple

COMMON_SKILLS_DATABASE = {
    # Programming Languages
    "python", "java", "c++", "c#", "javascript", "typescript", "r", "go", "rust", "scala", "kotlin", "ruby", "php", "swift", "sql", "bash", "shell",
    # Machine Learning & AI & Data Science
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision", "tf-idf", "naive bayes", 
    "scikit-learn", "tensorflow", "pytorch", "keras", "pandas", "numpy", "scipy", "xgboost", "lightgbm", "catboost",
    "random forest", "logistic regression", "linear regression", "clustering", "k-means", "transformers", "bert", "llms", 
    "vector databases", "opencv", "spacy", "nltk", "matplotlib", "seaborn", "tableau", "powerbi", "data analysis", 
    "data science", "statistics", "feature engineering", "a/b testing", "data mining", "spark", "pyspark",
    # Web Development
    "react", "react.js", "next.js", "vue", "vue.js", "angular", "node.js", "express", "express.js", "django", "flask", 
    "fastapi", "spring boot", "html", "html5", "css", "css3", "tailwind", "tailwind css", "bootstrap", "graphql", 
    "rest api", "restful apis", "redux", "zustand", "webpack", "jest", "mocha", "chai", "microservices", "web development",
    # Databases
    "mysql", "postgresql", "mongodb", "sqlite", "redis", "cassandra", "oracle", "snowflake", "dynamodb", "elasticsearch",
    # DevOps, Cloud & Tools
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins", "git", "github", "gitlab", "ci/cd", 
    "linux", "prometheus", "grafana", "elk stack", "helm", "argocd", "cloudwatch", "devops",
    # HR & Management
    "recruitment", "talent acquisition", "ats", "greenhouse", "lever", "workday", "employee relations", "onboarding", 
    "hris", "payroll", "performance management", "workforce planning", "salary negotiation", "sourcing",
    # Marketing & Business
    "seo", "sem", "ppc", "google ads", "google analytics", "content marketing", "social media marketing", "hubspot", 
    "mailchimp", "copywriting", "cro", "financial modeling", "forecasting", "budgeting", "valuation", "excel", "powerpoint"
}

def clean_text(text: str) -> str:
    """
    Cleans raw text by removing URLs, emails, phone numbers, special characters,
    and extra whitespace while preserving alphanumeric tokens.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # Remove Email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b', ' ', text)
    
    # Remove Phone numbers
    text = re.sub(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}', ' ', text)
    
    # Remove special punctuation & symbols but keep spaces
    text = re.sub(r'[^\w\s-]', ' ', text)
    
    # Replace hyphens with spaces for token separation
    text = text.replace('-', ' ')
    
    # Remove single characters and digits alone
    text = re.sub(r'\b[a-zA-Z]\b', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extracts plain text from PDF, DOCX, or TXT file bytes.
    """
    filename_lower = filename.lower()
    
    if filename_lower.endswith('.txt'):
        try:
            return file_bytes.decode('utf-8', errors='ignore')
        except Exception:
            return file_bytes.decode('latin-1', errors='ignore')
            
    elif filename_lower.endswith('.pdf'):
        try:
            import pypdf
            reader = pypdf.PdfReader(BytesIO(file_bytes))
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            return text
        except Exception as e:
            return f"Error extracting text from PDF: {str(e)}"
            
    elif filename_lower.endswith('.docx'):
        try:
            import docx
            doc = docx.Document(BytesIO(file_bytes))
            return "\n".join([p.text for p in doc.paragraphs if p.text])
        except Exception as e:
            return f"Error extracting text from DOCX: {str(e)}"
            
    else:
        # Fallback to UTF-8 decoding
        try:
            return file_bytes.decode('utf-8', errors='ignore')
        except Exception:
            return ""

def extract_contact_info(text: str) -> Dict[str, str]:
    """
    Extracts email and phone number from raw resume text.
    """
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    phone_pattern = r'(?:(?:\+?1\s*(?:[.-]\s*)?)?(?:\(\s*([2-9]1[02-9]|[2-9][02-8]1|[2-9][02-8][02-9])\s*\)|([2-9]1[02-9]|[2-9][02-8]1|[2-9][02-8][02-9]))\s*(?:[.-]\s*)?)?([2-9]1[02-9]|[2-9][02-9]1|[2-9][02-9]{2})\s*(?:[.-]\s*)?([0-9]{4})(?:\s*(?:#|x\.?|ext\.?|extension)\s*(\d+))?'
    
    emails = re.findall(email_pattern, text)
    phones = re.findall(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}', text)
    
    email = emails[0] if emails else "Not Detected"
    
    phone = "Not Detected"
    if phones:
        # Reconstruct matched phone tuple
        matched = "".join(phones[0]).strip()
        if len(matched) >= 7:
            phone = matched

    # Approximate Name: usually first non-empty line of resume
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    name = lines[0] if lines and len(lines[0].split()) <= 4 and not '@' in lines[0] else "Candidate"
    
    return {
        "name": name,
        "email": email,
        "phone": phone
    }

def extract_skills(text: str, custom_skills: List[str] = None) -> List[str]:
    """
    Extracts matching skills from text against common technical/domain taxonomy
    and any user-provided custom skill list.
    """
    text_lower = text.lower()
    matched_skills = set()
    
    target_skills = COMMON_SKILLS_DATABASE.copy()
    if custom_skills:
        for s in custom_skills:
            target_skills.add(s.strip().lower())
            
    for skill in target_skills:
        # Match as whole word / phrase
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            matched_skills.add(skill.title())
            
    return sorted(list(matched_skills))
