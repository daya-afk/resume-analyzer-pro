"""Skill vocabulary, skill detection and resume-section detection."""
import re

SKILL_VOCAB = [
    "python", "java", "c++", "c", "sql", "excel", "power bi", "tableau", "statistics",
    "pandas", "numpy", "scikit-learn", "machine learning", "deep learning", "tensorflow",
    "pytorch", "nlp", "natural language processing", "transformers", "generative ai", "llm",
    "rag", "embeddings", "vector database", "computer vision", "opencv", "data analysis",
    "data visualization", "feature engineering", "model deployment", "mlops", "html", "css",
    "javascript", "react", "node", "git", "api", "aws", "azure", "gcp", "cloud", "docker",
    "kubernetes", "linux", "jenkins", "terraform", "cybersecurity", "network security", "siem",
    "incident response", "solidworks", "autocad", "catia", "creo", "ansys", "cad", "cae",
    "embedded systems", "microcontrollers", "arduino", "stm32", "iot", "sensors", "matlab",
    "simulink", "plc", "testing", "selenium", "pytest", "research", "literature review",
    "scientific writing", "communication", "project management", "problem solving",
    "postgresql", "mysql", "mqtt", "rtos", "data cleaning", "web development",
    "power systems", "control systems", "requirements gathering",
    "django", "flask", "streamlit", "fastapi", "mongodb", "typescript", "keras",
    "ci/cd", "data structures", "algorithms", "software development", "rest api", "api testing",
    "prompt engineering", "text classification", "image processing", "model evaluation",
    "monitoring", "automation", "soc", "vulnerability assessment", "mechanical design", "gd&t",
    "electronics", "electrical circuits", "data modeling", "backup", "performance tuning",
    "stakeholder communication", "process analysis",
]

# Other spellings that mean the same skill.
ALIASES = {
    "scikit-learn": ["scikit learn", "sklearn"],
    "ci/cd": ["ci cd", "ci-cd", "cicd"],
    "react": ["reactjs", "react.js"],
    "node": ["nodejs"],
    "api": ["apis"],
    "rest api": ["rest apis", "restful api", "restful apis"],
    "power bi": ["powerbi"],
    "llm": ["llms", "large language models"],
    "gd&t": ["gd & t", "gd and t"],
    "postgresql": ["postgres"],
    "testing": ["unit testing", "software testing"],
}

SECTION_TERMS = {
    "Education": ["education", "qualification", "university", "degree", "b.e.", "b.tech", "m.tech"],
    "Experience": ["experience", "employment", "internship", "work history"],
    "Projects": ["projects", "project experience", "academic project"],
    "Skills": ["skills", "technical skills", "core competencies"],
    "Certifications": ["certification", "certifications", "certificate"],
}


def normalize(text: str) -> str:
    text = (text or "").lower()
    text = text.replace("scikit learn", "scikit-learn").replace("sklearn", "scikit-learn")
    return re.sub(r"\s+", " ", text).strip()


def find_skills(text: str) -> list:
    normalized = normalize(text)
    found = []
    for skill in SKILL_VOCAB:
        for term in [skill] + ALIASES.get(skill, []):
            if skill == "c":  # ignore initials ("C. Kumar"), "c#", "c++"
                pattern = r"(?<![a-z0-9.&-])c(?![a-z0-9+#&'-])(?!\.\s?[a-z])"
            else:
                pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9+#])"
            if re.search(pattern, normalized):
                found.append(skill)
                break
    return sorted(found)


def detect_sections(text: str) -> dict:
    lower = normalize(text)
    return {name: any(t in lower for t in terms) for name, terms in SECTION_TERMS.items()}
