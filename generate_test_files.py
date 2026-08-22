import json

job_descriptions = {
    "Data Scientist - NLP & Machine Learning": {
        "title": "Data Scientist - NLP & Machine Learning",
        "category": "Data Science",
        "description": "We are looking for a Data Scientist with expertise in Python, Machine Learning, Scikit-Learn, Pandas, NumPy, NLP, TF-IDF, Naive Bayes, SQL, and Streamlit. The candidate will build predictive models, automate resume screening pipelines, evaluate ML classifiers, and deploy production-ready solutions. Experience with PyTorch or TensorFlow, Docker, and AWS is a strong plus.",
        "required_skills": ["Python", "Machine Learning", "NLP", "TF-IDF", "Naive Bayes", "Scikit-Learn", "Pandas", "SQL", "Streamlit"]
    },
    "Full Stack Web Developer (React + Node)": {
        "title": "Full Stack Web Developer (React + Node)",
        "category": "Web Development",
        "description": "Seeking a Full Stack Developer experienced in React, Node.js, Express, TypeScript, JavaScript, MongoDB, PostgreSQL, REST APIs, HTML5, CSS3, Tailwind CSS, Redux Toolkit, and Docker. Must be capable of building responsive SPAs and scalable backend microservices.",
        "required_skills": ["React", "Node.js", "TypeScript", "JavaScript", "Express", "PostgreSQL", "MongoDB", "REST APIs", "Docker"]
    },
    "Cloud & DevOps Engineer": {
        "title": "Cloud & DevOps Engineer",
        "category": "DevOps & Cloud",
        "description": "Hiring a DevOps Engineer to design CI/CD pipelines and manage cloud infrastructure. Must be proficient in AWS, Docker, Kubernetes, Terraform, Linux, Bash, Jenkins, Prometheus, Grafana, and GitOps.",
        "required_skills": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD", "Linux", "Bash", "Jenkins", "Prometheus"]
    }
}

with open("/working_dir/c_008ec6eb37bbe951/resume_screening_system/data/sample_job_descriptions.json", "w") as f:
    json.dump(job_descriptions, f, indent=4)

# Create individual sample resume text files
resumes = {
    "john_doe_datascience.txt": """John Doe
Email: john.doe@example.com | Phone: +1-555-0192 | LinkedIn: linkedin.com/in/johndoe

SUMMARY
Data Scientist with 3+ years of experience designing and implementing machine learning solutions, NLP pipelines, and automated text classification systems.

TECHNICAL SKILLS
Languages: Python, SQL, R
Machine Learning & NLP: Scikit-Learn, TF-IDF, Naive Bayes, Pandas, NumPy, NLP, Transformers, NLTK, spaCy
Frameworks & Tools: Streamlit, FastAPI, Docker, Git, Tableau, AWS (EC2, S3)

EXPERIENCE
Machine Learning Engineer | Apex Analytics (2023 - Present)
- Designed an automated resume screening system using TF-IDF feature extraction and Multinomial Naive Bayes classification with 94% accuracy.
- Automated candidate shortlisting workflows, reducing HR review time by 65%.
- Built interactive Streamlit dashboard for recruiter evaluation and batch resume ranking.
- Implemented cosine similarity algorithms to match candidates against job descriptions.

EDUCATION
B.S. in Computer Science | State University (2019 - 2023)
""",
    "sarah_smith_webdev.txt": """Sarah Smith
Email: sarah.smith@example.com | GitHub: github.com/sarahsmith | Portfolio: sarahsmith.dev

SUMMARY
Frontend & Full Stack Web Developer with 4 years of experience building modern web applications using React, Next.js, TypeScript, and Node.js.

TECHNICAL SKILLS
Frontend: React, TypeScript, JavaScript (ES6+), Next.js, Redux Toolkit, Tailwind CSS, HTML5, CSS3
Backend: Node.js, Express, PostgreSQL, MongoDB, RESTful APIs, GraphQL
DevOps & Tools: Docker, Git, Webpack, Jest, Vercel, AWS S3

EXPERIENCE
Full Stack Developer | PixelCraft Solutions (2022 - Present)
- Developed responsive Single Page Applications (SPA) serving 50k+ daily active users.
- Built scalable REST APIs using Express and Node.js with PostgreSQL backend.
- Optimized frontend bundle size by 35% using code splitting and lazy loading.

EDUCATION
B.Tech in Information Technology | Tech Institute (2018 - 2022)
""",
    "alex_lee_devops.txt": """Alex Lee
Email: alex.lee@cloudops.io | Phone: +1-555-0143

SUMMARY
DevOps & Cloud Engineer with 5 years experience in AWS infrastructure, Kubernetes cluster management, Terraform IaC, and automated CI/CD pipelines.

TECHNICAL SKILLS
Cloud & Infrastructure: AWS (EC2, EKS, S3, RDS, IAM, CloudWatch), Terraform, Ansible
Containers & Orchestration: Docker, Kubernetes, Helm, ArgoCD
CI/CD & Scripting: Jenkins, GitLab CI, GitHub Actions, Linux (Ubuntu, RHEL), Bash, Python
Monitoring: Prometheus, Grafana, ELK Stack

EXPERIENCE
Senior DevOps Engineer | CloudScale Inc. (2021 - Present)
- Architected Kubernetes microservices infrastructure on AWS EKS using Terraform.
- Built end-to-end CI/CD deployment pipelines reducing release cycles from days to minutes.
- Maintained 99.99% system uptime through automated monitoring and alerting with Prometheus & Grafana.

EDUCATION
B.S. in Computer Engineering | National University (2017 - 2021)
""",
    "emma_watson_hr.txt": """Emma Watson
Email: emma.watson@talentgroup.com | LinkedIn: linkedin.com/in/emmawatson-hr

SUMMARY
Senior Human Resources & Talent Acquisition Specialist with 6+ years experience in technical recruiting, candidate screening, ATS pipeline management, and onboarding.

CORE COMPETENCIES
- Full-Cycle Talent Acquisition & Technical Sourcing
- Applicant Tracking Systems (ATS): Greenhouse, Lever, Workday
- Interview Coordination, Salary Benchmarking & Negotiation
- Employee Relations, HR Policies & Onboarding Automation

EXPERIENCE
Lead Talent Partner | TalentFirst Corp (2020 - Present)
- Managed full-cycle recruitment for Engineering, Product, and Data teams across US and EMEA.
- Screened over 1,500+ resumes annually, maintaining a 4.8/5 candidate satisfaction rating.
- Partnered with hiring managers to define job descriptions and scorecards.

EDUCATION
B.A. in Human Resource Management | Metropolitan College (2015 - 2019)
""",
    "michael_brown_marketing.txt": """Michael Brown
Email: mbrown@growthmarket.com | Phone: +1-555-0177

SUMMARY
Results-driven Digital Marketing Manager specializing in Search Engine Optimization (SEO), Pay-Per-Click (PPC), Google Ads, and Performance Marketing.

SKILLS & TOOLS
- SEO (SEMrush, Ahrefs, Screaming Frog, Technical SEO)
- PPC Advertising (Google Ads, Meta Ads Manager, LinkedIn Campaign Manager)
- Analytics & Reporting (Google Analytics 4, Looker Studio, Mixpanel)
- Content Strategy, Email Marketing (HubSpot, Mailchimp), Copywriting

EXPERIENCE
Digital Marketing Strategist | GrowthVanguard (2021 - Present)
- Managed $120k monthly PPC ad spend across Google Search and Social channels with 3.8x ROAS.
- Grew organic web traffic by 180% year-over-year through technical SEO and content optimization.

EDUCATION
B.S. in Marketing & Communications | City University (2017 - 2021)
"""
}

for filename, content in resumes.items():
    with open(f"/working_dir/c_008ec6eb37bbe951/resume_screening_system/data/test_resumes/{filename}", "w") as f:
        f.write(content.strip())

print("Test resumes and job descriptions generated successfully.")
