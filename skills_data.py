"""
Reference data used by the ATS analyzer:
- Master skill lists per broad tech domain (used for keyword / skill-gap matching)
- Strong action verbs (resumes scored higher when bullets start with these)
- Weak/filler verbs and phrases to flag
"""

SKILL_DOMAINS = {
    "Data Science / ML": [
        "python", "r", "sql", "pandas", "numpy", "scikit-learn", "sklearn",
        "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "random forest",
        "svm", "cnn", "rnn", "lstm", "transformer", "nlp", "computer vision",
        "deep learning", "machine learning", "regression", "classification",
        "clustering", "feature engineering", "hyperparameter tuning",
        "cross-validation", "shap", "matplotlib", "seaborn", "power bi",
        "tableau", "statistics", "a/b testing", "time series", "arima",
        "reinforcement learning", "mlops", "docker", "kubernetes", "airflow",
        "spark", "hadoop", "big data", "data visualization", "data cleaning",
    ],
    "Software Engineering": [
        "java", "c++", "c", "javascript", "typescript", "go", "rust",
        "data structures", "algorithms", "system design", "rest api",
        "microservices", "git", "github", "ci/cd", "unit testing", "agile",
        "scrum", "oop", "design patterns", "django", "flask", "fastapi",
        "react", "node.js", "sql", "nosql", "mongodb", "postgresql",
    ],
    "Embedded / Hardware": [
        "esp32", "arduino", "raspberry pi", "fpga", "vhdl", "verilog",
        "arm cortex", "8051", "embedded c", "rtos", "microcontroller",
        "iot", "sensor integration", "pcb design", "signal processing",
    ],
    "Cloud / DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
        "jenkins", "ci/cd", "linux", "bash", "cloud computing",
    ],
}

# Flatten for quick lookup
ALL_SKILLS = sorted({s for group in SKILL_DOMAINS.values() for s in group})

STRONG_ACTION_VERBS = [
    "achieved", "built", "created", "designed", "developed", "engineered",
    "implemented", "improved", "increased", "reduced", "optimized", "led",
    "managed", "launched", "automated", "deployed", "architected",
    "streamlined", "spearheaded", "delivered", "analyzed", "researched",
    "integrated", "collaborated", "mentored", "trained", "generated",
    "resolved", "accelerated", "established", "pioneered", "transformed",
]

WEAK_PHRASES = [
    "responsible for", "worked on", "helped with", "involved in",
    "duties included", "tasked with", "assisted in", "participated in",
]

SECTION_KEYWORDS = {
    "contact": ["email", "@", "phone", "linkedin", "github"],
    "education": ["education", "b.tech", "bachelor", "university", "college", "cgpa", "gpa"],
    "experience": ["experience", "intern", "internship", "work history"],
    "projects": ["project", "projects"],
    "skills": ["skill", "skills", "technical skills", "technologies"],
    "achievements": ["achievement", "award", "hackathon", "winner", "certification"],
}
