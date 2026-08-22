import pandas as pd
import random

categories = {
    "Data Science": [
        "Data Scientist with 4+ years of experience in Python, Machine Learning, Scikit-Learn, TensorFlow, PyTorch, SQL, Pandas, NumPy. Built predictive models, NLP pipelines, deep learning algorithms, TF-IDF text classification, regression, random forest, XGBoost. Deployed models on AWS EC2 with FastAPI and Docker. Experienced in statistical analysis, A/B testing, data visualization with Matplotlib, Seaborn, Tableau. Master's degree in Computer Science.",
        "Senior Machine Learning Engineer specializing in NLP, Computer Vision, Big Data. Proficient in Python, Spark, PySpark, Scikit-Learn, HuggingFace Transformers, BERT, LLMs, Vector Databases. Designed recommendation systems and sentiment analysis classifiers. Strong knowledge of feature engineering, hyperparameter tuning, model evaluation (ROC-AUC, Precision, Recall). AWS Sagemaker, Kubernetes, CI/CD for ML.",
        "Junior Data Analyst & ML enthusiast with hands-on experience in Python, R, SQL, PowerBI, Tableau, Scikit-Learn. Performed exploratory data analysis (EDA), data cleaning, linear regression, logistic regression, decision trees, clustering (K-Means). Built dashboards and automated ETL pipelines using Apache Airflow and PostgreSQL. Bachelor of Technology in Computer Science.",
        "AI Research Scientist experienced in Deep Learning, Reinforcement Learning, Neural Networks, PyTorch, CUDA, JAX, Python, C++. Published research papers in computer vision and natural language processing. Developed generative models, GANs, diffusion models, speech recognition architectures. Excellent problem solving and mathematical modeling skills.",
        "Data Science Intern skilled in Python, Scikit-Learn, Pandas, NumPy, NLP, TF-IDF, Naive Bayes, Classification algorithms. Built resume parsing and text summarization tools. Created interactive web apps with Streamlit. Strong foundation in probability, statistics, linear algebra, and data wrangling.",
        "Lead Data Scientist leading ML/AI initiatives. Experience in predictive maintenance, churn prediction, fraud detection using Gradient Boosting, LightGBM, CatBoost. Built data pipelines with Kafka, Snowflake, dbt. Implemented MLflow for experiment tracking and model registry. Mentored junior data scientists.",
        "Machine Learning Researcher with background in Statistical Modeling, Time Series Forecasting (ARIMA, Prophet, LSTM), Bayesian Statistics, Python, Stan, Scikit-Learn. Worked on financial forecasting and anomaly detection models. MS in Applied Statistics.",
        "NLP Engineer focused on text mining, information extraction, named entity recognition (NER), spaCy, NLTK, TF-IDF, Naive Bayes, Word2Vec, GloVe, Transformer models. Built document classification and intent recognition engines for enterprise chatbots."
    ],
    "Web Development": [
        "Full Stack Web Developer with 5 years experience in JavaScript, TypeScript, React, Next.js, Node.js, Express, MongoDB, PostgreSQL. Developed scalable responsive single-page web applications (SPA), RESTful APIs, GraphQL microservices. Proficient with Redux Toolkit, Tailwind CSS, HTML5, CSS3, Webpack, Jest. Implemented JWT authentication, OAuth2, payment gateway integration with Stripe.",
        "Frontend Engineer proficient in React, Vue.js, JavaScript (ES6+), TypeScript, HTML5, CSS3/SASS, Bootstrap, Material UI, Figma to HTML. Strong understanding of responsive web design, cross-browser compatibility, web performance optimization, accessibility (WCAG), state management with Zustand and Redux.",
        "Backend Developer skilled in Node.js, Express.js, NestJS, TypeScript, PostgreSQL, MongoDB, Redis, Docker, Microservices. Designed secure REST APIs, WebSocket real-time communication, caching layers, and database migrations. Experienced in unit testing with Mocha/Chai, CI/CD pipelines with GitHub Actions.",
        "Full Stack Engineer with expertise in MERN stack (MongoDB, Express, React, Node.js). Built e-commerce platform with real-time inventory tracking, shopping cart, checkout workflow, and admin dashboard. Familiar with Docker, AWS S3, CloudFront, Nginx, and agile methodology.",
        "Web Developer Intern skilled in HTML, CSS, JavaScript, Bootstrap, React, Git, GitHub. Created responsive landing pages, portfolio websites, and CRUD web applications. Integrated third-party REST APIs and worked with async JavaScript, Promises, Fetch API.",
        "Senior Frontend Architect specializing in Angular, RxJS, TypeScript, NgRx, HTML5, SCSS, Web Components. Built enterprise-grade SaaS dashboards with complex data grids, charting libraries (D3.js, Chart.js), internationalization (i18n), micro-frontends.",
        "Full Stack Developer proficient in Python, Django, Flask, HTML, CSS, JavaScript, HTMX, Tailwind, SQLite, PostgreSQL. Built content management systems (CMS), blog engines, authentication modules, and background task processing with Celery and Redis."
    ],
    "Java Development": [
        "Senior Java Developer with 6+ years experience in Java 17, Spring Boot, Spring Cloud, Hibernate, JPA, Microservices architecture, REST APIs. Designed distributed systems with Apache Kafka, RabbitMQ, Docker, Kubernetes. Database design with Oracle SQL, MySQL, PostgreSQL. Strong knowledge of multithreading, concurrency, design patterns, JUnit, Mockito, Maven.",
        "Java Software Engineer experienced in Core Java, Spring Framework, Spring MVC, Spring Security, RESTful Web Services, JSON, XML. Implemented role-based access control, token-based authentication (JWT), transaction management. Proficient in Git, Jira, Agile Scrum, SonarQube for code quality.",
        "Java Full Stack Developer with skills in Java, Spring Boot, React, JavaScript, HTML5, CSS3, Hibernate, MySQL, Jenkins, Docker. Built end-to-end enterprise applications, integrated backend microservices with frontend components, created automated integration tests.",
        "Junior Java Developer with strong fundamentals in Core Java (OOP, Collections, Streams, Exception Handling, I/O), JDBC, Servlets, Spring Boot, SQL. Built employee management system, library catalog system, and REST APIs. Bachelor's in Information Technology.",
        "Enterprise Java Backend Engineer specializing in high-throughput banking systems. Expertise in Spring Boot, Apache Kafka, Cassandra, Redis caching, gRPC, Docker, Kubernetes, AWS EKS. Skilled in performance tuning, JVM profiling, memory leak analysis with JProfiler."
    ],
    "DevOps & Cloud": [
        "DevOps Engineer with 5 years experience in AWS, Terraform, Kubernetes (EKS), Docker, Linux administration, Bash, Python scripting. Built robust CI/CD pipelines with GitLab CI, Jenkins, GitHub Actions. Managed infrastructure as code (IaC), VPC, IAM, EC2, S3, RDS, CloudWatch. Implemented monitoring with Prometheus and Grafana.",
        "Cloud Infrastructure Architect experienced in Multi-cloud (AWS, Azure, GCP), Kubernetes, Helm, Ansible, Terraform, Vault, Consul. Designed zero-downtime blue/green deployments, auto-scaling clusters, site reliability engineering (SRE) practices, disaster recovery plans.",
        "Site Reliability Engineer (SRE) skilled in Linux system internals, networking (TCP/IP, DNS, SSL/TLS), shell scripting, Python, Prometheus, Grafana, ELK Stack (Elasticsearch, Logstash, Kibana), Jaeger tracing. Reduced MTTR by 40% and improved 99.99% system availability.",
        "DevOps Automation Engineer focused on containerization (Docker, Podman), orchestration (Kubernetes), GitOps (ArgoCD, Flux), Infrastructure as Code (Terraform). Automated infrastructure provisioning, secret management, and compliance scanning in CI/CD pipelines.",
        "Junior Cloud & DevOps Engineer with certifications in AWS Certified Solutions Architect and CKA. Proficient in Linux, Bash, Git, Docker, Kubernetes basics, Jenkins, Python. Built automated build and deployment scripts for microservices."
    ],
    "Human Resources": [
        "Senior Human Resources Manager with 8+ years experience in full-cycle recruitment, talent acquisition, employee relations, onboarding, performance management, HR policies. Experienced with HRIS platforms (Workday, BambooHR, ADP), applicant tracking systems (ATS), LinkedIn Recruiter. Excellent communication, negotiation, and conflict resolution skills.",
        "Talent Acquisition Specialist specializing in technical hiring for software engineering, data science, and product teams. Sourced top talent through Boolean search, social recruiting, campus hiring. Managed interview scheduling, salary negotiations, candidate shortlisting, diversity and inclusion initiatives.",
        "HR Generalist with hands-on experience in employee onboarding, payroll processing, statutory compliance, benefits administration, employee engagement surveys, exit interviews. Facilitated training workshops, team building activities, and annual performance reviews.",
        "Recruiting Coordinator and HR Associate skilled in screening resumes, scheduling interviews, managing candidate pipelines in ATS (Greenhouse, Lever), coordinating job postings across platforms (Indeed, Glassdoor, LinkedIn), reference checks, preparing offer letters.",
        "HR Operations Manager skilled in workforce planning, organizational development, employee retention strategies, compensation & benefits (C&B) benchmarking, labor laws, conflict management, HR analytics and reporting."
    ],
    "Digital Marketing": [
        "Digital Marketing Manager with 6+ years experience in SEO (Search Engine Optimization), SEM/PPC (Google Ads, Bing Ads), Social Media Marketing (Facebook, Instagram, LinkedIn, TikTok), Content Marketing, Email Marketing (Mailchimp, HubSpot). Proven track record of scaling organic traffic by 250% and improving ROAS.",
        "SEO Specialist & Content Strategist proficient in keyword research (Ahrefs, SEMrush), on-page SEO, technical SEO, backlink building, Google Analytics 4 (GA4), Google Search Console. Created data-driven content calendars and optimized high-ranking landing pages.",
        "Performance Marketing Lead specializing in paid advertising campaigns, conversion rate optimization (CRO), A/B testing, pixel tracking, Google Tag Manager. Managed monthly ad budgets over $100k with CAC reduction and high ROI.",
        "Social Media & Influencer Marketing Specialist skilled in social media strategy, community management, influencer outreach, copywriting, Canva, Adobe Creative Suite, Hootsuite, Sprout Social. Drove engagement growth across multi-channel brand campaigns.",
        "Marketing Analyst skilled in marketing analytics, attribution modeling, Google Data Studio / Looker Studio, SQL, Python, Excel, HubSpot CRM. Analyzed campaign performance, customer journey funnels, and retention rates."
    ],
    "Cybersecurity": [
        "Cybersecurity Analyst with experience in threat intelligence, vulnerability assessment, penetration testing, SIEM (Splunk, QRadar), network security, firewall configuration, incident response. Certified Ethical Hacker (CEH), CompTIA Security+. Knowledge of ISO 27001, NIST framework.",
        "Information Security Engineer skilled in Application Security (AppSec), OWASP Top 10, SAST/DAST tools (SonarQube, Burp Suite), cryptography, identity and access management (IAM), zero-trust architecture. Performed secure code reviews and red team assessments.",
        "SOC Analyst (Security Operations Center) monitoring security events, investigating alerts, performing root cause analysis, malware triage, endpoint detection and response (EDR with CrowdStrike, SentinelOne). Created custom detection rules and runbooks."
    ],
    "Financial Analyst": [
        "Financial Analyst with 4 years experience in financial modeling, forecasting, budgeting, variance analysis, DCF valuation, corporate finance. Advanced Excel (VBA, Macros, Pivot Tables), PowerBI, Bloomberg Terminal, SQL. Prepared monthly executive financial presentations.",
        "Investment Banking Analyst experienced in M&A financial modeling, LBO models, pitch deck preparation, equity research, industry benchmarking, financial statement analysis (Income Statement, Balance Sheet, Cash Flow). Strong valuation skills.",
        "Corporate Finance Associate skilled in FP&A (Financial Planning & Analysis), KPI tracking, capital expenditure analysis, cost optimization, SAP ERP, Oracle Financials. Collaborated with department heads on annual operating budgets."
    ]
}

data = []
# Generate augmented samples by combining templates and variations
for cat, resumes in categories.items():
    for resume in resumes:
        data.append({"Category": cat, "Resume": resume})
    # create combinations / synthetic variations to give a robust dataset
    for i in range(15):
        base = random.choice(resumes)
        words = base.split(". ")
        random.shuffle(words)
        varied_resume = ". ".join(words) + f" Proven track record of excellence in {cat} projects and team collaboration."
        data.append({"Category": cat, "Resume": varied_resume})

df = pd.DataFrame(data)
df.to_csv("/working_dir/c_008ec6eb37bbe951/resume_screening_system/data/sample_resumes.csv", index=False)
print(f"Generated dataset with {len(df)} samples across {len(categories)} categories.")
