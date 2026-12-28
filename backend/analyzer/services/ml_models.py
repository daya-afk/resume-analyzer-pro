"""
Machine-learning job matcher.

Four classifiers vote on the closest job:
  1. Multinomial Naive Bayes
  2. Logistic Regression
  3. Linear SVM
  4. Neural Network (MLP)   <-- the AI model added in the merged version

Match score = required skills found in the resume / total required skills.
The classifiers and TF-IDF similarity never change the percentage; they are
shown for comparison and only break ties between equal scores.

NOTE: the job catalogue / training set are synthetic demonstration data.
Replace JOB_DATA with verified job descriptions for real-world use.
"""
import random
from collections import Counter
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .skills import find_skills, normalize

JOB_DATA = [
    {"title": "Data Analyst", "category": "Data", "skills": "python sql excel power bi tableau statistics data cleaning data visualization pandas"},
    {"title": "Data Scientist", "category": "Data", "skills": "python machine learning statistics pandas numpy scikit-learn model evaluation feature engineering"},
    {"title": "Machine Learning Engineer", "category": "AI/ML", "skills": "python machine learning deep learning scikit-learn tensorflow pytorch model deployment mlops"},
    {"title": "AI Engineer", "category": "AI/ML", "skills": "python generative ai llm rag embeddings vector database prompt engineering deep learning"},
    {"title": "NLP Engineer", "category": "AI/ML", "skills": "python nlp natural language processing transformers llm text classification embeddings"},
    {"title": "Computer Vision Engineer", "category": "AI/ML", "skills": "python computer vision opencv deep learning image processing pytorch tensorflow"},
    {"title": "Software Developer", "category": "Software", "skills": "python java c++ data structures algorithms git api software development testing"},
    {"title": "Web Developer", "category": "Software", "skills": "html css javascript react node web development rest api git"},
    {"title": "Full Stack Developer", "category": "Software", "skills": "html css javascript react node django python sql api git docker"},
    {"title": "Backend Developer", "category": "Software", "skills": "python java node sql api database docker testing backend"},
    {"title": "Cloud Engineer", "category": "Cloud/DevOps", "skills": "aws azure gcp cloud docker kubernetes linux ci cd terraform monitoring"},
    {"title": "DevOps Engineer", "category": "Cloud/DevOps", "skills": "linux docker kubernetes ci cd jenkins aws terraform automation monitoring"},
    {"title": "Cybersecurity Analyst", "category": "Cybersecurity", "skills": "network security soc siem incident response vulnerability assessment linux python"},
    {"title": "Mechanical Design Engineer", "category": "Mechanical", "skills": "solidworks autocad catia creo cad cae mechanical design gd t ansys"},
    {"title": "Embedded Systems Engineer", "category": "Embedded", "skills": "c c++ embedded systems microcontrollers arduino stm32 rtos electronics"},
    {"title": "IoT Engineer", "category": "Embedded", "skills": "iot embedded systems sensors mqtt python microcontrollers cloud electronics"},
    {"title": "Research Assistant - AI", "category": "Research", "skills": "research literature review python machine learning data analysis scientific writing statistics"},
    {"title": "Business Analyst", "category": "Business", "skills": "requirements gathering sql excel power bi stakeholder communication process analysis"},
    {"title": "QA Automation Engineer", "category": "Software", "skills": "testing selenium python java automation pytest api testing ci cd"},
    {"title": "Database Administrator", "category": "Data", "skills": "sql database postgresql mysql backup performance tuning data modeling"},
    {"title": "Electrical Engineer", "category": "Engineering", "skills": "electrical circuits matlab simulink plc control systems power systems"},
]

# What each job requires. "a|b" means any one of them is enough.
JOB_REQUIREMENTS = {
    "Data Analyst": ["python", "sql", "excel", "power bi|tableau", "statistics", "data cleaning", "data visualization", "pandas"],
    "Data Scientist": ["python", "machine learning", "statistics", "pandas", "numpy", "scikit-learn", "model evaluation", "feature engineering"],
    "Machine Learning Engineer": ["python", "machine learning", "deep learning", "scikit-learn", "tensorflow|pytorch|keras", "model deployment", "mlops"],
    "AI Engineer": ["python", "generative ai|llm", "rag", "embeddings", "vector database", "prompt engineering", "deep learning"],
    "NLP Engineer": ["python", "nlp|natural language processing", "transformers", "llm", "text classification", "embeddings"],
    "Computer Vision Engineer": ["python", "computer vision", "opencv", "deep learning", "image processing", "pytorch|tensorflow|keras"],
    "Software Developer": ["python|java|c++", "data structures", "algorithms", "git", "api|rest api", "software development", "testing"],
    "Web Developer": ["html", "css", "javascript|typescript", "react", "node", "web development", "api|rest api", "git"],
    "Full Stack Developer": ["html", "css", "javascript|typescript", "react", "node|django|flask|fastapi", "python|java|javascript|typescript", "sql|postgresql|mysql|mongodb", "api|rest api", "git", "docker"],
    "Backend Developer": ["python|java|node", "sql|postgresql|mysql|mongodb", "api|rest api", "docker", "testing|pytest"],
    "Cloud Engineer": ["aws|azure|gcp", "cloud|aws|azure|gcp", "docker", "kubernetes", "linux", "ci/cd", "terraform", "monitoring"],
    "DevOps Engineer": ["linux", "docker", "kubernetes", "ci/cd", "jenkins", "aws|azure|gcp", "terraform", "automation", "monitoring"],
    "Cybersecurity Analyst": ["network security|cybersecurity", "soc", "siem", "incident response", "vulnerability assessment", "linux", "python"],
    "Mechanical Design Engineer": ["solidworks|catia|creo", "autocad|cad", "cae|ansys", "mechanical design", "gd&t"],
    "Embedded Systems Engineer": ["c|c++", "embedded systems", "microcontrollers|arduino|stm32", "rtos", "electronics"],
    "IoT Engineer": ["iot", "embedded systems", "sensors", "mqtt", "python|c|c++", "microcontrollers|arduino|stm32", "cloud|aws|azure|gcp", "electronics"],
    "Research Assistant - AI": ["research", "literature review", "python", "machine learning", "data analysis", "scientific writing", "statistics"],
    "Business Analyst": ["requirements gathering", "sql", "excel", "power bi|tableau", "stakeholder communication|communication", "process analysis"],
    "QA Automation Engineer": ["testing", "selenium|pytest", "python|java", "automation", "api testing", "ci/cd"],
    "Database Administrator": ["sql", "postgresql|mysql", "backup", "performance tuning", "data modeling"],
    "Electrical Engineer": ["electrical circuits", "matlab|simulink", "plc", "control systems", "power systems"],
}

MODEL_NAMES = [
    "Multinomial Naive Bayes",
    "Logistic Regression",
    "Linear SVM",
    "Neural Network (MLP)",
]


def job_text(job: dict) -> str:
    return f"{job['category']} {job['skills']}"


def skill_text(skills) -> str:
    """Models see only detected skills, never names, colleges or filler words."""
    return "|".join(sorted(skills))


def make_vectorizer():
    return TfidfVectorizer(token_pattern=r"[^|]+", sublinear_tf=True)


def build_training_frame(variants_per_job: int = 60, seed: int = 42):
    """Synthetic training data: random subsets of each job's required skills."""
    rng = random.Random(seed)
    texts, titles = [], []
    for title, requirements in JOB_REQUIREMENTS.items():
        for n in range(variants_per_job):
            k = len(requirements) if n == 0 else rng.randint(2, len(requirements))
            chosen = [rng.choice(r.split("|")) for r in rng.sample(requirements, k)]
            texts.append(skill_text(set(chosen)))
            titles.append(title)
    return texts, titles


def make_models() -> dict:
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
            max_iter=600, random_state=42,
        ),
    }


@lru_cache(maxsize=1)
def train_models():
    texts, titles = build_training_frame()
    vectorizer = make_vectorizer()
    X = vectorizer.fit_transform(texts)
    models = make_models()
    for model in models.values():
        model.fit(X, titles)
    return vectorizer, models


def recommend_jobs(resume_text: str, top_n: int = 5) -> dict:
    """Returns {'suggestions': [...], 'predictions': [...]}."""
    resume_norm = normalize(resume_text)
    if not resume_norm:
        return {"suggestions": [], "predictions": []}

    vectorizer, models = train_models()
    resume_skills = set(find_skills(resume_text))
    resume_vec = vectorizer.transform([skill_text(resume_skills)])
    job_matrix = vectorizer.transform(
        [skill_text(o for r in JOB_REQUIREMENTS[j["title"]] for o in r.split("|")) for j in JOB_DATA])
    sims = cosine_similarity(resume_vec, job_matrix).ravel()

    coverage = {
        title: sum(any(o in resume_skills for o in r.split("|")) for r in reqs) / len(reqs)
        for title, reqs in JOB_REQUIREMENTS.items()
    }
    best = max(coverage.values())
    eligible = {t for t, c in coverage.items() if best > 0 and c == best}

    predictions = []
    for name in MODEL_NAMES:
        model = models[name]
        if not eligible:  # nothing to judge, so the model abstains
            predictions.append({"algorithm": name, "predicted_job": "No matching skills",
                                "own_choice": "-", "confidence": None})
            continue
        has_proba = hasattr(model, "predict_proba")
        scores = (model.predict_proba if has_proba else model.decision_function)(resume_vec)[0]
        ranked = [str(model.classes_[i]) for i in np.argsort(scores)[::-1]]
        # The vote goes to the model's highest-ranked job among the best-scoring jobs.
        label = next(t for t in ranked if t in eligible)
        confidence = None
        if has_proba:
            confidence = round(float(scores[list(model.classes_).index(label)]) * 100, 1)
        predictions.append({"algorithm": name, "predicted_job": label,
                            "own_choice": ranked[0], "confidence": confidence})

    votes = Counter(p["predicted_job"] for p in predictions)
    n_models = len(predictions) or 1

    rows = []
    for i, job in enumerate(JOB_DATA):
        matched, missing = [], []
        for requirement in JOB_REQUIREMENTS[job["title"]]:
            options = requirement.split("|")
            hit = next((o for o in options if o in resume_skills), None)
            if hit:
                matched.append(hit)
            else:
                missing.append(" / ".join(options))
        total = len(matched) + len(missing)
        score = 100 * len(matched) / total
        if not matched:
            continue
        rows.append({
            "title": job["title"],
            "category": job["category"],
            "match_score": round(score, 1),
            "matched_skills": sorted(set(matched)),
            "matched_count": len(matched),
            "required_count": total,
            "similarity": float(sims[i]),
            "skills_to_learn": missing,
            "model_votes": votes.get(job["title"], 0),
        })

    rows.sort(key=lambda r: (r["match_score"], r["model_votes"], r["similarity"]), reverse=True)
    return {"suggestions": rows[:top_n], "predictions": predictions}


@lru_cache(maxsize=1)
def evaluate_models() -> list:
    """5-fold stratified CV (vectorizer fitted inside each fold, so no leakage)."""
    texts, titles = build_training_frame()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, model in make_models().items():
        pipe = make_pipeline(make_vectorizer(), model)
        scores = cross_val_score(pipe, texts, titles, cv=cv, scoring="accuracy")
        results.append({
            "algorithm": name,
            "mean_cv_accuracy": round(float(np.mean(scores)) * 100, 1),
            "std_dev": round(float(np.std(scores)) * 100, 1),
            "folds": int(len(scores)),
            "samples": len(texts),
        })
    return results
