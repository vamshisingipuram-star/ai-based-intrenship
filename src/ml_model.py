"""
ML model utilities: TF-IDF + Logistic Regression (balanced)
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+/\\s]", " ", text)
    text = re.sub(r"[,]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_skills(skills: str) -> List[str]:
    return _split_skills(normalize_text(skills))


def normalize_education(education: str) -> str:
    return normalize_text(education)


def map_education_level(education: str) -> str:
    text = normalize_text(education)
    if any(k in text for k in ["phd", "doctorate", "doctor"]):
        return "Doctorate"
    if any(k in text for k in ["m.tech", "mtech", "m.sc", "msc", "masters", "mba", "mca"]):
        return "Postgraduate"
    if any(k in text for k in ["b.tech", "btech", "b.e", "be", "b.sc", "bsc", "bca", "bcom", "ba", "bachelor"]):
        return "Undergraduate"
    if any(k in text for k in ["diploma", "polytechnic"]):
        return "Diploma"
    if any(k in text for k in ["12th", "high school", "higher secondary", "hsc", "senior secondary"]):
        return "High School"
    return "General Education"


def _guess_columns(df: pd.DataFrame) -> Tuple[str, str, str]:
    cols = [c.strip() for c in df.columns]
    lower_map = {c.lower(): c for c in cols}

    def pick(options: List[str]) -> str:
        for opt in options:
            if opt in lower_map:
                return lower_map[opt]
        for opt in options:
            for c in cols:
                if opt in c.lower():
                    return c
        return ""

    edu_col = pick(["education", "edu", "degree", "qualification"])
    skills_col = pick(["skills", "skillset", "technical skills", "skill"])
    domain_col = pick(["internship domain", "domain", "career", "job role", "role", "field"])

    if not (edu_col and skills_col and domain_col):
        raise ValueError(
            "Could not infer columns. Ensure CSV has Education, Skills, and Domain columns."
        )

    return edu_col, skills_col, domain_col


def _split_skills(skills: str) -> List[str]:
    parts = re.split(r"[,/;|]", skills or "")
    return [p.strip().lower() for p in parts if p.strip()]


def build_domain_skill_map(df: pd.DataFrame, skills_col: str, domain_col: str, top_n: int = 15) -> Dict[str, List[str]]:
    domain_skills: Dict[str, Counter] = defaultdict(Counter)

    for _, row in df.iterrows():
        domain = str(row[domain_col]).strip()
        skills = _split_skills(str(row[skills_col]))
        for s in skills:
            domain_skills[domain][s] += 1

    domain_top: Dict[str, List[str]] = {}
    for domain, counter in domain_skills.items():
        domain_top[domain] = [s for s, _ in counter.most_common(top_n)]

    return domain_top


def build_training_data(
    df: pd.DataFrame, edu_col: str, skills_col: str, interests_col: str, domain_col: str
) -> Tuple[List[str], List[str]]:
    # Use only input features (education + skills + interests)
    X = []
    y = []
    for _, row in df.iterrows():
        edu = normalize_text(str(row[edu_col]))
        skills = normalize_text(str(row[skills_col]))
        interests = normalize_text(str(row[interests_col]))
        X.append(f"{edu} {skills} {interests}")
        y.append(str(row[domain_col]).strip())
    return X, y


def train_model(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, List[str]]]:
    edu_col, skills_col, domain_col = _guess_columns(df)
    interests_col = ""
    for c in df.columns:
        if "interest" in c.lower():
            interests_col = c
            break
    if not interests_col:
        interests_col = skills_col

    X, y = build_training_data(df, edu_col, skills_col, interests_col, domain_col)

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )
    model.fit(X, y)

    domain_skill_map = build_domain_skill_map(df, skills_col, domain_col)
    return model, domain_skill_map


def _contains_any(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


def _contains_all(text: str, keywords: List[str]) -> bool:
    return all(k in text for k in keywords)


def rule_based_domain(education: str, skills: str) -> str:
    blob = normalize_text(f"{education} {skills}")
    if _contains_any(blob, ["ece", "embedded", "vlsi"]):
        return "Embedded / VLSI"
    if _contains_any(blob, ["web", "html", "css", "javascript", "react", "frontend", "front-end"]):
        return "Web Development"
    if _contains_all(blob, ["python", "machine learning"]) or _contains_any(blob, ["ml", "data science"]):
        return "Data Science"
    if _contains_any(blob, ["java"]):
        return "Software Development"
    if _contains_any(blob, ["cloud", "devops", "aws", "azure", "gcp"]):
        return "DevOps"
    return ""


def predict_domain(model: Pipeline, education: str, skills: str) -> Tuple[str, float]:
    override = rule_based_domain(education, skills)
    if override:
        return override, 1.0

    user_text = f"{normalize_text(education)} {normalize_text(skills)}"
    pred = model.predict([user_text])[0]
    confidence = 0.0
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = model.predict_proba([user_text])[0]
        confidence = float(proba[list(clf.classes_).index(pred)])
    return pred, confidence


def predict_top_domains(model: Pipeline, education: str, skills: str, top_n: int = 3) -> List[Tuple[str, float]]:
    user_text = f"{normalize_text(education)} {normalize_text(skills)}"
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = model.predict_proba([user_text])[0]
        pairs = list(zip(list(clf.classes_), proba))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_n]
    pred = model.predict([user_text])[0]
    return [(pred, 0.0)]


def predict_top_domains_json(
    model: Pipeline, education: str, skills: str, top_n: int = 3
) -> Dict[str, List[Dict[str, float]]]:
    pairs = predict_top_domains(model, education, skills, top_n=top_n)
    return {
        "top_domains": [
            {"domain": domain, "confidence": float(score)}
            for domain, score in pairs
        ]
    }


def predict_multi_label_domains(
    model: Pipeline, education: str, skills: str, threshold: float = 0.25, top_n: int = 6
) -> List[Tuple[str, float]]:
    user_text = f"{normalize_text(education)} {normalize_text(skills)}"
    clf = model.named_steps["clf"]
    if not hasattr(clf, "predict_proba"):
        pred = model.predict([user_text])[0]
        return [(pred, 0.0)]
    proba = model.predict_proba([user_text])[0]
    pairs = list(zip(list(clf.classes_), proba))
    pairs.sort(key=lambda x: x[1], reverse=True)
    selected = [item for item in pairs if item[1] >= threshold]
    if not selected:
        selected = pairs[:3]
    return selected[:top_n]


def predict_multi_label_domains_json(
    model: Pipeline, education: str, skills: str, threshold: float = 0.25, top_n: int = 6
) -> Dict[str, List[Dict[str, float]]]:
    pairs = predict_multi_label_domains(model, education, skills, threshold=threshold, top_n=top_n)
    return {
        "ranked_domains": [
            {"domain": domain, "confidence": float(score)}
            for domain, score in pairs
        ]
    }


def missing_skills(domain_skill_map: Dict[str, List[str]], domain: str, skills: str, top_n: int = 3) -> List[str]:
    user_skills = set(_split_skills(skills))
    domain_skills = domain_skill_map.get(domain, [])
    missing = [s for s in domain_skills if s not in user_skills]
    return missing[:top_n]


def linkedin_links(domain: str) -> List[str]:
    base = "https://www.linkedin.com/jobs/search/?keywords="
    location = "&location=India"
    queries = [
        f"Internship {domain}",
        f"{domain} Internship",
        f"{domain} Intern Internship",
    ]
    return [f"{base}{q.replace(' ', '%20')}{location}" for q in queries]
