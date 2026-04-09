from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List
from urllib.parse import quote_plus


SEMANTIC_MATCH_THRESHOLD = 0.50
PARTIAL_MATCH_THRESHOLD = 0.50
DEFAULT_MARKET_SCORE = 0.65
BASELINE_MATCH_FLOOR = 40
BASELINE_MATCH_BOOST = 20
CORE_SKILL_BOOST_FACTOR = 1.10
CORE_SKILL_MAJOR_BONUS = 15
STRONG_SKILL_SET_BONUS = 10
CORE_SKILL_HIGH_COVERAGE_BONUS = 12
MIN_STRONG_PROFILE_SCORE = 50

DOMAIN_SKILL_DATABASE_EXPANSION: dict[str, list[str]] = {
    "data science": [
        "python",
        "pandas",
        "numpy",
        "statistics",
        "machine learning",
        "deep learning",
        "data visualization",
        "tableau",
        "power bi",
        "sql",
        "scikit-learn",
        "tensorflow",
        "pytorch",
        "feature engineering",
    ],
    "data analyst": [
        "sql",
        "excel",
        "power bi",
        "tableau",
        "statistics",
        "data visualization",
        "pandas",
        "business intelligence",
    ],
    "backend": [
        "node.js",
        "express.js",
        "rest api",
        "mongodb",
        "postgresql",
        "authentication",
        "docker",
        "api development",
        "microservices",
        "git",
    ],
    "software": [
        "java",
        "python",
        "data structures",
        "algorithms",
        "oop",
        "git",
        "api development",
        "testing",
    ],
    "web": [
        "html",
        "css",
        "javascript",
        "react",
        "node.js",
        "frontend development",
        "responsive design",
    ],
    "devops": [
        "docker",
        "kubernetes",
        "linux",
        "aws",
        "azure",
        "ci/cd",
        "terraform",
        "monitoring",
    ],
    "cloud": [
        "aws",
        "azure",
        "gcp",
        "terraform",
        "kubernetes",
        "docker",
        "cloud engineering",
    ],
    "ai": [
        "machine learning",
        "deep learning",
        "natural language processing",
        "pytorch",
        "tensorflow",
        "python",
        "scikit-learn",
    ],
}

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "data science": ["data scientist", "machine learning intern", "data analyst"],
    "data analytics": ["data analyst", "business analyst", "power bi intern"],
    "full stack development": ["full stack developer", "mern stack intern", "web developer"],
    "backend development": ["backend developer", "node js developer", "api developer"],
    "frontend development": ["frontend developer", "react developer", "ui developer"],
    "cybersecurity": ["cyber security intern", "security analyst", "penetration tester"],
    "software development": ["software developer", "backend developer", "full stack developer"],
    "web development": ["web developer", "frontend developer", "react developer"],
    "ai / ml": ["machine learning intern", "artificial intelligence intern", "deep learning intern"],
    "devops": ["devops intern", "site reliability intern", "cloud devops"],
    "cloud engineering": ["cloud engineer", "aws intern", "azure intern"],
    "embedded / vlsi": ["embedded systems intern", "vlsi intern", "firmware developer"],
}

SKILL_NORMALIZATION_DICTIONARY: dict[str, str] = {
    "node": "node.js",
    "node js": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "powerbi": "power bi",
    "power bi": "power bi",
    "tableau": "tableau",
    "express": "express.js",
    "expressjs": "express.js",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "rest api": "api development",
    "apis": "api development",
    "api": "api development",
    "frontend": "frontend development",
    "front end": "frontend development",
    "backend": "backend development",
    "fullstack": "full stack development",
    "data viz": "data visualization",
    "data visualisation": "data visualization",
    "tableau visualization": "data visualization",
    "power bi visualization": "data visualization",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "postgres": "postgresql",
    "mongo": "mongodb",
}

SKILL_SYNONYMS: dict[str, list[str]] = {
    "node.js": ["express.js", "api development", "backend development"],
    "react": ["frontend development", "javascript", "web development"],
    "machine learning": ["scikit-learn", "tensorflow", "pytorch", "deep learning"],
    "data visualization": ["power bi", "tableau", "dashboarding", "business intelligence", "matplotlib", "seaborn"],
    "backend development": ["api development", "node.js", "express.js", "spring boot", "django", "flask", "fastapi"],
    "frontend development": ["react", "javascript", "html", "css", "ui", "ux"],
    "data analysis": ["sql", "excel", "statistics", "power bi", "tableau", "pandas"],
    "devops": ["docker", "kubernetes", "ci/cd", "linux", "cloud computing"],
    "cloud engineering": ["aws", "azure", "gcp", "kubernetes", "terraform"],
    "problem solving": ["data structures", "algorithms", "logical reasoning"],
}

SKILL_GROUPS: dict[str, list[str]] = {
    "data visualization": ["data visualization", "tableau", "power bi", "matplotlib", "seaborn"],
    "machine learning": ["ml", "machine learning", "scikit-learn", "tensorflow", "pytorch"],
    "backend development": ["backend development", "node.js", "express.js", "api development", "django", "flask", "fastapi"],
    "frontend development": ["frontend development", "react", "javascript", "html", "css"],
    "data analysis": ["data analysis", "sql", "excel", "statistics", "pandas", "business intelligence"],
    "cloud engineering": ["cloud engineering", "aws", "azure", "gcp", "terraform", "kubernetes"],
    "devops": ["devops", "docker", "kubernetes", "ci/cd", "linux", "monitoring"],
    "problem solving": ["problem solving", "data structures", "algorithms", "logical reasoning"],
}

DOMAIN_SKILL_WEIGHTS: dict[str, dict[str, list[str]]] = {
    "data science": {
        "core": ["python", "machine learning", "statistics", "sql"],
        "supporting": ["pandas", "numpy", "feature engineering", "data visualization"],
        "tools": ["tableau", "power bi", "excel", "scikit-learn"],
    },
    "data analytics": {
        "core": ["sql", "statistics", "data analysis"],
        "supporting": ["excel", "pandas", "data visualization", "business intelligence"],
        "tools": ["power bi", "tableau"],
    },
    "backend development": {
        "core": ["backend development", "api development", "problem solving"],
        "supporting": ["node.js", "express.js", "postgresql", "mongodb", "authentication"],
        "tools": ["docker", "git", "testing"],
    },
    "software development": {
        "core": ["python", "java", "problem solving"],
        "supporting": ["oop", "data structures", "algorithms", "api development"],
        "tools": ["git", "testing"],
    },
    "web development": {
        "core": ["frontend development", "javascript", "responsive design"],
        "supporting": ["react", "html", "css", "backend development"],
        "tools": ["git", "testing"],
    },
    "ai / ml": {
        "core": ["python", "machine learning", "problem solving"],
        "supporting": ["deep learning", "natural language processing", "statistics", "data visualization"],
        "tools": ["scikit-learn", "tensorflow", "pytorch"],
    },
    "devops": {
        "core": ["devops", "linux", "cloud engineering"],
        "supporting": ["docker", "kubernetes", "ci/cd", "terraform"],
        "tools": ["aws", "azure", "monitoring"],
    },
    "cloud engineering": {
        "core": ["cloud engineering", "aws", "problem solving"],
        "supporting": ["azure", "gcp", "terraform", "kubernetes"],
        "tools": ["docker", "linux", "monitoring"],
    },
    "embedded / vlsi": {
        "core": ["embedded systems", "embedded c", "microcontrollers"],
        "supporting": ["firmware", "rtos", "verilog", "vlsi"],
        "tools": ["git", "testing"],
    },
}

STRONG_CORE_COMBINATIONS: tuple[tuple[str, ...], ...] = (
    ("python", "sql", "problem solving"),
    ("python", "machine learning", "statistics"),
    ("node.js", "api development", "problem solving"),
    ("react", "javascript", "problem solving"),
    ("aws", "docker", "linux"),
)

WEIGHT_BY_LEVEL = {
    "core": 3.0,
    "supporting": 2.0,
    "tools": 1.0,
}

COMPOSITE_SKILL_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("data visualization", "power bi", "tableau"), "data visualization"),
    (("power bi", "tableau"), "data visualization"),
)

EMBEDDED_SYSTEMS_SKILLS = [
    "embedded systems",
    "embedded c",
    "microcontrollers",
    "verilog",
    "vlsi",
    "firmware",
    "rtos",
]

DOMAIN_PROGRESSIONS: dict[str, dict[str, list[str]]] = {
    "data science": {
        "foundation": ["pandas", "numpy", "data visualization", "statistics", "machine learning"],
        "intermediate": ["feature engineering", "model evaluation", "scikit-learn", "deep learning", "time series"],
        "advanced": ["natural language processing", "model deployment", "mlops", "experiment tracking", "distributed training"],
        "industry": ["llms", "generative ai", "transformers", "rag systems", "model optimization"],
    },
    "data analytics": {
        "foundation": ["excel", "pandas", "data visualization", "business intelligence", "statistics"],
        "intermediate": ["power bi", "tableau", "dashboard design", "a b testing", "data storytelling"],
        "advanced": ["data modeling", "etl pipelines", "forecasting", "stakeholder analytics", "product analytics"],
        "industry": ["semantic models", "analytics engineering", "dbt", "experimentation platforms", "decision intelligence"],
    },
    "backend development": {
        "foundation": ["express.js", "postgresql", "mongodb", "authentication", "api development"],
        "intermediate": ["system design basics", "testing", "redis", "docker", "message queues"],
        "advanced": ["microservices", "observability", "performance tuning", "event-driven architecture", "security hardening"],
        "industry": ["distributed systems", "kubernetes", "service mesh", "chaos engineering", "platform engineering"],
    },
    "software development": {
        "foundation": ["oop", "data structures", "algorithms", "testing", "git"],
        "intermediate": ["api development", "database design", "system design basics", "debugging", "design patterns"],
        "advanced": ["performance optimization", "scalability", "secure coding", "concurrency", "observability"],
        "industry": ["distributed systems", "architecture reviews", "reliability engineering", "platform tooling", "technical leadership"],
    },
    "web development": {
        "foundation": ["html", "css", "javascript", "react", "responsive design"],
        "intermediate": ["state management", "api integration", "frontend testing", "accessibility", "performance optimization"],
        "advanced": ["typescript", "next.js", "design systems", "frontend architecture", "web security"],
        "industry": ["server side rendering", "micro frontends", "observability", "edge rendering", "design tokens"],
    },
    "ai / ml": {
        "foundation": ["statistics", "data visualization", "scikit-learn", "feature engineering", "model evaluation"],
        "intermediate": ["deep learning", "natural language processing", "computer vision", "model deployment", "mlops"],
        "advanced": ["transformers", "vector databases", "llm fine tuning", "rag systems", "evaluation frameworks"],
        "industry": ["generative ai", "agent systems", "model optimization", "alignment", "inference engineering"],
    },
    "devops": {
        "foundation": ["linux", "docker", "ci/cd", "aws", "monitoring"],
        "intermediate": ["kubernetes", "terraform", "networking", "logging", "infrastructure as code"],
        "advanced": ["observability", "security hardening", "autoscaling", "disaster recovery", "cost optimization"],
        "industry": ["platform engineering", "service mesh", "policy as code", "sre practices", "multi cloud operations"],
    },
    "cloud engineering": {
        "foundation": ["aws", "azure", "gcp", "linux", "terraform"],
        "intermediate": ["kubernetes", "network architecture", "iam", "monitoring", "docker"],
        "advanced": ["resilience engineering", "cost optimization", "cloud security", "multi region architecture", "incident response"],
        "industry": ["platform engineering", "service mesh", "finops", "governance automation", "hybrid cloud"],
    },
    "embedded / vlsi": {
        "foundation": ["embedded c", "microcontrollers", "firmware", "rtos", "verilog"],
        "intermediate": ["protocols", "debugging", "pcb basics", "fpga basics", "device drivers"],
        "advanced": ["vlsi", "verification", "real time optimization", "low power design", "embedded linux"],
        "industry": ["asic flow", "formal verification", "hardware acceleration", "signal integrity", "functional safety"],
    },
}

GENERIC_PROGRESSIONS: dict[str, list[str]] = {
    "foundation": ["problem solving", "testing", "git", "project execution", "debugging"],
    "intermediate": ["system design basics", "api development", "database design", "performance optimization", "documentation"],
    "advanced": ["scalability", "observability", "security hardening", "automation", "architecture patterns"],
    "industry": ["distributed systems", "platform engineering", "technical leadership", "cost optimization", "reliability engineering"],
}


def _clean(text: str) -> str:
    cleaned = (text or "").lower().strip()
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[(){}\[\]]", " ", cleaned)
    cleaned = re.sub(r"[^\w+.#/\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _normalize_composite_skill(cleaned: str) -> str:
    for tokens, canonical in COMPOSITE_SKILL_PATTERNS:
        if all(token in cleaned for token in tokens):
            return canonical
    return ""


@lru_cache(maxsize=2048)
def canonicalize_skill(skill: str) -> str:
    cleaned = _clean(skill)
    if not cleaned:
        return ""
    composite = _normalize_composite_skill(cleaned)
    if composite:
        return composite
    return SKILL_NORMALIZATION_DICTIONARY.get(cleaned, cleaned)


def _canonical_group(skill: str) -> str:
    canonical = canonicalize_skill(skill)
    if not canonical:
        return ""
    for group, aliases in SKILL_GROUPS.items():
        normalized_aliases = {canonicalize_skill(item) for item in aliases}
        if canonical == canonicalize_skill(group) or canonical in normalized_aliases:
            return canonicalize_skill(group)
    for group, related in SKILL_SYNONYMS.items():
        if canonical == group:
            return group
        if canonical in {canonicalize_skill(item) for item in related}:
            return group
    return canonical


def normalize_skill_list(skills: Iterable[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for raw in skills:
        canonical = canonicalize_skill(raw)
        if not canonical:
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        unique.append(canonical)
    return unique


def normalize_skill_text(skills_text: str) -> list[str]:
    parts = re.split(r"[,;|]", skills_text or "")
    expanded: list[str] = []
    for part in parts:
        split_parts = re.split(r"\s/\s|/", part)
        for item in split_parts:
            expanded.append(item)
        expanded.append(part)
    return normalize_skill_list(expanded)


def _group_aliases(skill: str) -> list[str]:
    canonical = canonicalize_skill(skill)
    if not canonical:
        return []
    related = {canonical}
    for group, aliases in SKILL_GROUPS.items():
        normalized_group = canonicalize_skill(group)
        normalized_aliases = {canonicalize_skill(item) for item in aliases}
        if canonical == normalized_group or canonical in normalized_aliases:
            related.add(normalized_group)
            related.update(item for item in normalized_aliases if item)
    for group, aliases in SKILL_SYNONYMS.items():
        normalized_group = canonicalize_skill(group)
        normalized_aliases = {canonicalize_skill(item) for item in aliases}
        if canonical == normalized_group or canonical in normalized_aliases:
            related.add(normalized_group)
            related.update(item for item in normalized_aliases if item)
    return sorted(item for item in related if item)


def _domain_profile_key(domain: str) -> str:
    normalized = _clean(domain)
    for hint in DOMAIN_SKILL_WEIGHTS:
        if hint in normalized or normalized in hint:
            return hint
    if "data analyst" in normalized:
        return "data analytics"
    if "backend" in normalized:
        return "backend development"
    if "frontend" in normalized or "web" in normalized:
        return "web development"
    if "software" in normalized or "full stack" in normalized:
        return "software development"
    if "ai" in normalized or "ml" in normalized:
        return "ai / ml"
    if "cloud" in normalized:
        return "cloud engineering"
    if "devops" in normalized:
        return "devops"
    if "embedded" in normalized or "vlsi" in normalized:
        return "embedded / vlsi"
    return "software development"


def _build_weighted_requirements(domain: str, skills: list[str]) -> list[SkillRequirement]:
    profile = DOMAIN_SKILL_WEIGHTS.get(_domain_profile_key(domain), {})
    used_labels: set[str] = set()
    requirements: list[SkillRequirement] = []

    for category in ("core", "supporting", "tools"):
        for raw_skill in profile.get(category, []):
            label = _canonical_group(raw_skill) or canonicalize_skill(raw_skill)
            if not label or label in used_labels:
                continue
            aliases = tuple(_group_aliases(label))
            requirements.append(
                SkillRequirement(
                    label=label,
                    aliases=aliases or (label,),
                    weight=WEIGHT_BY_LEVEL[category],
                    category=category,
                )
            )
            used_labels.add(label)

    for raw_skill in skills:
        label = _canonical_group(raw_skill) or canonicalize_skill(raw_skill)
        if not label or label in used_labels:
            continue
        category = "tools"
        if len(requirements) < 4:
            category = "supporting"
        aliases = tuple(_group_aliases(label))
        requirements.append(
            SkillRequirement(
                label=label,
                aliases=aliases or (label,),
                weight=WEIGHT_BY_LEVEL[category],
                category=category,
            )
        )
        used_labels.add(label)
    return requirements


def extract_skills_from_text(text: str, vocabulary: Iterable[str]) -> list[str]:
    normalized_text = _clean(text)
    if not normalized_text:
        return []
    found: list[str] = []
    for raw in vocabulary:
        token = canonicalize_skill(raw)
        if not token:
            continue
        if re.fullmatch(r"[a-z0-9]+", token):
            if re.search(r"\b" + re.escape(token) + r"\b", normalized_text):
                found.append(token)
        elif token in normalized_text:
            found.append(token)
    words = normalized_text.split()
    ngrams: list[str] = []
    for n in (1, 2, 3, 4):
        for idx in range(0, max(0, len(words) - n + 1)):
            ngrams.append(" ".join(words[idx : idx + n]))
    return normalize_skill_list(found + ngrams)


def _expand_synonyms(skills: list[str]) -> list[str]:
    expanded = list(normalize_skill_list(skills))
    for skill in list(expanded):
        for canonical, related in SKILL_SYNONYMS.items():
            normalized_related = {canonicalize_skill(item) for item in related}
            if skill == canonical or skill in normalized_related:
                if canonical not in expanded:
                    expanded.append(canonical)
                for rel in normalized_related:
                    if rel and rel not in expanded:
                        expanded.append(rel)
    return normalize_skill_list(expanded)


@dataclass
class EmbeddingBackend:
    model_name: str = "all-MiniLM-L6-v2"
    _model: object | None = None
    _enabled: bool = False
    _cache: dict[str, object] | None = None

    def __post_init__(self):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
            self._enabled = True
        except Exception:
            self._model = None
            self._enabled = False
        self._cache = {}

    def encode_one(self, text: str):
        cleaned = canonicalize_skill(text) or _clean(text)
        if cleaned in self._cache:
            return self._cache[cleaned]
        if self._enabled and self._model is not None:
            encoded = self._model.encode(cleaned)
        else:
            encoded = cleaned
        self._cache[cleaned] = encoded
        return encoded

    def encode(self, texts: list[str]):
        return [self.encode_one(text) for text in texts]

    def cosine(self, left, right) -> float:
        if self._enabled:
            from sentence_transformers import util  # type: ignore

            return float(util.cos_sim(left, right).item())
        left_tokens = set(str(left).split())
        right_tokens = set(str(right).split())
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


@dataclass(frozen=True)
class SkillRequirement:
    label: str
    aliases: tuple[str, ...]
    weight: float
    category: str


class CareerIntelligenceEngine:
    def __init__(self, domain_skill_map: Dict[str, List[str]], market_demand: Dict[str, float]):
        self.market_demand = market_demand or {}
        self.embedder = EmbeddingBackend()
        self.domain_skill_map = self._build_domain_skill_map(domain_skill_map)
        self.domain_requirements = {
            domain: _build_weighted_requirements(domain, skills)
            for domain, skills in self.domain_skill_map.items()
        }
        self._domain_skill_embeddings = self._precompute_domain_embeddings()

    def _build_domain_skill_map(self, source: Dict[str, List[str]]) -> Dict[str, List[str]]:
        merged: Dict[str, List[str]] = {}
        for domain, skills in (source or {}).items():
            normalized = normalize_skill_list(skills)
            if "embedded" in domain.lower() or "vlsi" in domain.lower():
                normalized = normalize_skill_list(normalized + EMBEDDED_SYSTEMS_SKILLS)
            for hint, extra_skills in DOMAIN_SKILL_DATABASE_EXPANSION.items():
                if hint in domain.lower():
                    normalized = normalize_skill_list(normalized + extra_skills)
            merged[domain] = normalize_skill_list(normalized)
        return merged

    def _precompute_domain_embeddings(self) -> Dict[str, list[object]]:
        return {
            domain: self.embedder.encode(skills)
            for domain, skills in self.domain_skill_map.items()
        }

    def _best_user_match(self, requirement: SkillRequirement, user_skills: list[str]) -> tuple[float, str]:
        normalized_user_skills = normalize_skill_list(user_skills)
        if not normalized_user_skills:
            return 0.0, ""

        requirement_aliases = list(dict.fromkeys(requirement.aliases or (requirement.label,)))
        requirement_texts = self.embedder.encode(requirement_aliases)
        user_vecs = self.embedder.encode(normalized_user_skills)

        best_score = 0.0
        best_skill = ""
        for user_idx, user_skill in enumerate(normalized_user_skills):
            if user_skill in requirement_aliases:
                return 1.0, user_skill
            for alias_idx, _ in enumerate(requirement_aliases):
                score = self.embedder.cosine(user_vecs[user_idx], requirement_texts[alias_idx])
                if score > best_score:
                    best_score = score
                    best_skill = user_skill
        if best_score >= SEMANTIC_MATCH_THRESHOLD:
            return min(1.0, best_score), best_skill
        if best_score >= PARTIAL_MATCH_THRESHOLD:
            return 0.5, best_skill
        return 0.0, ""

    def _has_strong_core_skills(self, user_skills: list[str]) -> bool:
        normalized = set(_expand_synonyms(normalize_skill_list(user_skills)))
        for combo in STRONG_CORE_COMBINATIONS:
            if all(canonicalize_skill(skill) in normalized for skill in combo):
                return True
        return False

    def keyword_match_score(self, domain: str, user_skills: list[str]) -> float:
        requirements = self.domain_requirements.get(domain, [])
        if not requirements:
            return 0.0
        weighted_hits = 0.0
        total_weight = 0.0
        for requirement in requirements:
            total_weight += requirement.weight
            similarity, _ = self._best_user_match(requirement, user_skills)
            if similarity >= SEMANTIC_MATCH_THRESHOLD:
                weighted_hits += requirement.weight
            elif similarity >= PARTIAL_MATCH_THRESHOLD:
                weighted_hits += requirement.weight * 0.5
        return weighted_hits / max(1.0, total_weight)

    def _core_requirements(self, domain: str) -> list[SkillRequirement]:
        return [item for item in self.domain_requirements.get(domain, []) if item.category == "core"]

    def _core_skill_match_details(self, domain: str, user_skills: list[str]) -> dict[str, list[str]]:
        normalized_user_skills = normalize_skill_list(user_skills)
        matching_core_skills: list[str] = []
        partial_core_skills: list[str] = []
        matched_user_skills: list[str] = []
        missing_core_skills: list[str] = []

        for requirement in self._core_requirements(domain):
            similarity, user_skill = self._best_user_match(requirement, normalized_user_skills)
            if similarity >= SEMANTIC_MATCH_THRESHOLD:
                matching_core_skills.append(requirement.label)
                if user_skill:
                    matched_user_skills.append(user_skill)
            elif similarity >= PARTIAL_MATCH_THRESHOLD:
                partial_core_skills.append(requirement.label)
                if user_skill:
                    matched_user_skills.append(user_skill)
            else:
                missing_core_skills.append(requirement.label)

        return {
            "matching_core_skills": normalize_skill_list(matching_core_skills),
            "partial_matching_core_skills": normalize_skill_list(partial_core_skills),
            "matched_user_skills": normalize_skill_list(matched_user_skills),
            "missing_core_skills": normalize_skill_list(missing_core_skills),
        }

    def _core_match_metrics(self, domain: str, user_skills: list[str]) -> dict[str, float | int]:
        core_requirements = self._core_requirements(domain)
        if not core_requirements:
            return {
                "core_skill_count": 0,
                "core_matched_count": 0,
                "high_confidence_core_count": 0,
                "core_coverage_ratio": 0.0,
            }

        matched_count = 0
        high_confidence_count = 0
        for requirement in core_requirements:
            similarity, _ = self._best_user_match(requirement, user_skills)
            if similarity >= PARTIAL_MATCH_THRESHOLD:
                matched_count += 1
            if similarity >= SEMANTIC_MATCH_THRESHOLD:
                high_confidence_count += 1

        return {
            "core_skill_count": len(core_requirements),
            "core_matched_count": matched_count,
            "high_confidence_core_count": high_confidence_count,
            "core_coverage_ratio": matched_count / max(1, len(core_requirements)),
        }

    def _strong_skill_count(self, domain: str, user_skills: list[str]) -> int:
        requirements = self.domain_requirements.get(domain, [])
        strong_matches = 0
        for requirement in requirements:
            similarity, _ = self._best_user_match(requirement, user_skills)
            if similarity >= SEMANTIC_MATCH_THRESHOLD:
                strong_matches += 1
        return strong_matches

    def _user_skill_focus_score(self, domain: str, user_skills: list[str]) -> float:
        normalized_user_skills = normalize_skill_list(user_skills)
        requirements = self.domain_requirements.get(domain, [])
        if not normalized_user_skills or not requirements:
            return 0.0

        aligned_skill_score = 0.0
        for user_skill in normalized_user_skills:
            best_for_skill = 0.0
            for requirement in requirements:
                similarity, matched_skill = self._best_user_match(requirement, [user_skill])
                if matched_skill:
                    best_for_skill = max(best_for_skill, similarity)
            aligned_skill_score += best_for_skill

        return aligned_skill_score / max(1.0, float(len(normalized_user_skills)))

    def _direct_domain_overlap_score(self, domain: str, user_skills: list[str]) -> float:
        normalized_user_skills = normalize_skill_list(user_skills)
        domain_skills = self.domain_skill_map.get(domain, [])
        if not normalized_user_skills or not domain_skills:
            return 0.0

        matched = 0.0
        for domain_skill in domain_skills:
            aliases = set(_group_aliases(domain_skill) or [canonicalize_skill(domain_skill)])
            if not aliases:
                continue
            if any(user_skill in aliases for user_skill in normalized_user_skills):
                matched += 1.0
                continue
            if any(
                self._best_user_match(
                    SkillRequirement(
                        label=canonicalize_skill(domain_skill) or domain_skill,
                        aliases=tuple(sorted(aliases)),
                        weight=1.0,
                        category="tools",
                    ),
                    [user_skill],
                )[0]
                >= PARTIAL_MATCH_THRESHOLD
                for user_skill in normalized_user_skills
            ):
                matched += 0.5

        return matched / max(1.0, float(len(domain_skills)))

    def _core_skill_bonus(self, domain: str, user_skills: list[str], semantic_score: float) -> float:
        metrics = self._core_match_metrics(domain, user_skills)
        core_bonus = 0.0

        if int(metrics["core_matched_count"]) >= 2:
            core_bonus += CORE_SKILL_MAJOR_BONUS / 100.0
        if float(metrics["core_coverage_ratio"]) >= 0.60:
            core_bonus += CORE_SKILL_HIGH_COVERAGE_BONUS / 100.0
        if self._strong_skill_count(domain, user_skills) >= 3:
            core_bonus += STRONG_SKILL_SET_BONUS / 100.0
        if self._has_strong_core_skills(user_skills):
            core_bonus += 0.15
        if semantic_score >= 0.70:
            core_bonus += 0.08

        return min(0.45, core_bonus)

    def closest_matching_skills(self, user_skill: str, domain: str, top_k: int = 3) -> list[str]:
        user = canonicalize_skill(user_skill)
        candidates = self.domain_skill_map.get(domain, [])
        if not user or not candidates:
            return []
        user_vec = self.embedder.encode([user])[0]
        candidate_vecs = self._domain_skill_embeddings.get(domain, [])
        scored = []
        for idx, candidate in enumerate(candidates):
            scored.append((self.embedder.cosine(user_vec, candidate_vecs[idx]), candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [name for _, name in scored[:top_k]]

    def semantic_skill_matches(self, domain: str, user_skills: list[str], threshold: float = SEMANTIC_MATCH_THRESHOLD) -> dict[str, list[str]]:
        requirements = self.domain_requirements.get(domain, [])
        user = normalize_skill_list(user_skills)
        if not user or not requirements:
            return {"matching_skills": [], "missing_skills": [item.label for item in requirements]}

        core_details = self._core_skill_match_details(domain, user)
        matching: list[str] = []
        partial_matches: list[str] = []
        matched_user_skills: list[str] = []
        for requirement in requirements:
            score, user_skill = self._best_user_match(requirement, user)
            if score >= 1.0 or score >= threshold:
                matching.append(requirement.label)
                if user_skill:
                    matched_user_skills.append(user_skill)
            elif score > 0:
                partial_matches.append(requirement.label)
                if user_skill:
                    matched_user_skills.append(user_skill)

        missing = [item.label for item in requirements if item.label not in matching and item.label not in partial_matches]
        return {
            "matching_skills": matching,
            "partial_matching_skills": partial_matches,
            "matching_core_skills": list(core_details.get("matching_core_skills", [])),
            "partial_matching_core_skills": list(core_details.get("partial_matching_core_skills", [])),
            "matched_user_skills": normalize_skill_list(matched_user_skills + list(core_details.get("matched_user_skills", []))),
            "missing_skills": normalize_skill_list(
                list(core_details.get("missing_core_skills", [])) + missing[:2]
            )[:4],
        }

    def embedding_similarity_score(self, domain: str, user_skills: list[str]) -> float:
        user = normalize_skill_list(user_skills)
        requirements = self.domain_requirements.get(domain, [])
        if not user or not requirements:
            return 0.0
        weighted_score = 0.0
        total_weight = 0.0
        for requirement in requirements:
            similarity, _ = self._best_user_match(requirement, user)
            weighted_score += requirement.weight * similarity
            total_weight += requirement.weight
        return weighted_score / max(1.0, total_weight)

    def readiness_match_score(self, domain: str, user_skills: list[str]) -> dict[str, float | int | bool]:
        normalized_user_skills = normalize_skill_list(user_skills)
        semantic_score = self.embedding_similarity_score(domain, normalized_user_skills)
        keyword_score = self.keyword_match_score(domain, normalized_user_skills)
        core_bonus = self._core_skill_bonus(domain, normalized_user_skills, semantic_score)
        metrics = self._core_match_metrics(domain, normalized_user_skills)

        final_score = (semantic_score * 0.5) + (keyword_score * 0.3) + (core_bonus * 0.2)
        display_score = int(round(final_score * 100))

        if float(metrics["core_coverage_ratio"]) >= 0.60:
            display_score += CORE_SKILL_HIGH_COVERAGE_BONUS
        if int(metrics["core_matched_count"]) >= 2:
            display_score += CORE_SKILL_MAJOR_BONUS
        if self._strong_skill_count(domain, normalized_user_skills) >= 3:
            display_score += STRONG_SKILL_SET_BONUS
        if self._has_strong_core_skills(normalized_user_skills):
            display_score = int(round(display_score * 1.15))

        if (
            int(metrics["core_matched_count"]) >= 2
            or self._strong_skill_count(domain, normalized_user_skills) >= 3
            or self._has_strong_core_skills(normalized_user_skills)
        ):
            display_score = max(display_score, MIN_STRONG_PROFILE_SCORE)

        return {
            "semantic_score": round(semantic_score, 4),
            "keyword_score": round(keyword_score, 4),
            "core_skill_bonus": round(core_bonus, 4),
            "final_score": round(final_score, 4),
            "match_percentage": min(100, display_score),
            "core_skill_count": int(metrics["core_skill_count"]),
            "core_matched_count": int(metrics["core_matched_count"]),
            "core_coverage_ratio": round(float(metrics["core_coverage_ratio"]), 4),
            "strong_skill_count": self._strong_skill_count(domain, normalized_user_skills),
            "strong_core_skill_combo": self._has_strong_core_skills(normalized_user_skills),
        }

    def market_score(self, domain: str) -> float:
        return float(self.market_demand.get(domain, DEFAULT_MARKET_SCORE))

    def rank_domains(self, user_skills: list[str]) -> list[dict[str, float | str]]:
        normalized_user_skills = normalize_skill_list(user_skills)
        ranked: list[dict[str, float | str]] = []
        for domain in self.domain_skill_map:
            keyword = self.keyword_match_score(domain, normalized_user_skills)
            embedding = self.embedding_similarity_score(domain, normalized_user_skills)
            core_metrics = self._core_match_metrics(domain, normalized_user_skills)
            core_coverage = float(core_metrics.get("core_coverage_ratio", 0.0))
            focus_score = self._user_skill_focus_score(domain, normalized_user_skills)
            direct_overlap = self._direct_domain_overlap_score(domain, normalized_user_skills)
            market = self.market_score(domain)
            final = (
                (keyword * 0.25)
                + (embedding * 0.25)
                + (core_coverage * 0.20)
                + (focus_score * 0.10)
                + (direct_overlap * 0.15)
                + (market * 0.05)
            )

            # Penalize broad/noisy skill sets from overpowering weak domain evidence.
            if keyword < 0.35 and embedding < 0.35:
                final *= 0.82
            if focus_score < 0.35:
                final *= 0.90
            if direct_overlap < 0.20:
                final *= 0.88

            ranked.append(
                {
                    "domain": domain,
                    "keyword_match_score": float(keyword),
                    "embedding_similarity": float(embedding),
                    "core_coverage_ratio": float(core_coverage),
                    "focus_score": float(focus_score),
                    "direct_overlap_score": float(direct_overlap),
                    "market_score": float(market),
                    "final_score": float(final),
                    "confidence_score": float(
                        min(
                            1.0,
                            (embedding * 0.25)
                            + (keyword * 0.25)
                            + (core_coverage * 0.20)
                            + (focus_score * 0.10)
                            + (direct_overlap * 0.20),
                        )
                    ),
                }
            )
        ranked.sort(key=lambda item: float(item["final_score"]), reverse=True)
        return ranked

    def select_domain(self, user_skills: list[str]) -> str:
        ranked = self.rank_domains(user_skills)
        return str(ranked[0]["domain"]) if ranked else "Software Development"

    def skill_gap(self, domain: str, user_skills: list[str], threshold: float = SEMANTIC_MATCH_THRESHOLD) -> dict[str, object]:
        requirements = self.domain_requirements.get(domain, [])
        semantic = self.semantic_skill_matches(domain, user_skills, threshold=threshold)
        matching = list(semantic.get("matching_skills", []))
        partial_matching = list(semantic.get("partial_matching_skills", []))
        missing = list(semantic.get("missing_skills", []))
        matching_core_skills = list(semantic.get("matching_core_skills", []))
        partial_matching_core_skills = list(semantic.get("partial_matching_core_skills", []))
        score_card = self.readiness_match_score(domain, user_skills)
        raw_percentage = int(round(float(score_card.get("final_score", 0.0)) * 100))
        adjusted_percentage = int(score_card.get("match_percentage", raw_percentage))

        if adjusted_percentage >= 80:
            readiness_level = "Internship Ready"
            display_percentage = 100
        elif adjusted_percentage >= 60:
            readiness_level = "Progressing"
            display_percentage = adjusted_percentage
        else:
            readiness_level = "Developing"
            display_percentage = adjusted_percentage
        summary = (
            f"You currently match {len(matching)} core requirement groups and partially match {len(partial_matching)} more. "
            f"You should learn {len(missing)} additional skills to improve internship readiness."
        )
        return {
            "matching_skills": matching,
            "partial_matching_skills": partial_matching,
            "matching_core_skills": matching_core_skills,
            "partial_matching_core_skills": partial_matching_core_skills,
            "matched_user_skills": list(semantic.get("matched_user_skills", [])),
            "missing_skills": missing,
            "match_percentage": display_percentage,
            "raw_match_percentage": raw_percentage,
            "adjusted_match_percentage": adjusted_percentage,
            "readiness_level": readiness_level,
            "confidence_score": round(min(1.0, float(score_card.get("final_score", 0.0)) + float(score_card.get("core_skill_bonus", 0.0))), 2),
            "core_skill_boost_applied": bool(score_card.get("strong_core_skill_combo", False)),
            "semantic_score": float(score_card.get("semantic_score", 0.0)),
            "keyword_score": float(score_card.get("keyword_score", 0.0)),
            "core_skill_bonus": float(score_card.get("core_skill_bonus", 0.0)),
            "core_coverage_ratio": float(score_card.get("core_coverage_ratio", 0.0)),
            "summary": summary,
        }


def internship_keywords_for_domain(domain: str) -> list[str]:
    normalized = _normalize_domain_label(domain)
    selected: list[str] = []
    for key, keywords in DOMAIN_KEYWORDS.items():
        if normalized == key or key in normalized or normalized in key:
            for keyword in keywords:
                if keyword not in selected:
                    selected.append(keyword)
    if normalized and normalized not in selected:
        selected.append(normalized)
    return selected[:5]


def internship_search_links(domain: str) -> list[dict[str, str]]:
    keywords = internship_keywords_for_domain(domain)
    results: list[dict[str, str]] = []
    for keyword in keywords:
        normalized_keyword = keyword.strip()
        query_text = normalized_keyword if "intern" in normalized_keyword.lower() else f"{normalized_keyword} intern"
        title_text = normalized_keyword.title() if "intern" in normalized_keyword.lower() else f"{normalized_keyword.title()} Intern"
        linked_in_query = quote_plus(query_text)
        internshala_url = _internshala_url_from_keyword(keyword)
        linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={linked_in_query}"
        results.append(
            {
                "platform": "Internshala",
                "title": title_text,
                "url": internshala_url,
                "apply_link": internshala_url,
                "keyword": keyword,
            }
        )
        results.append(
            {
                "platform": "LinkedIn",
                "title": title_text,
                "url": linkedin_url,
                "apply_link": linkedin_url,
                "keyword": keyword,
            }
        )
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in results:
        marker = (item["platform"], item["url"])
        if marker in seen:
            continue
        seen.add(marker)
        deduped.append(item)
    return deduped


def _normalize_domain_label(domain: str) -> str:
    label = (domain or "").strip().lower()
    label = re.sub(r"\s+", " ", label)
    return label


def _to_slug(keyword: str) -> str:
    slug = (keyword or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug)
    return slug.strip("-")


def _internshala_url_from_keyword(keyword: str) -> str:
    slug = _to_slug(keyword)
    if slug.endswith("-internship"):
        return f"https://internshala.com/internships/{slug}"
    return f"https://internshala.com/internships/{slug}-internship"


def internshala_search_urls(domain: str, min_results: int = 3) -> list[dict[str, str]]:
    results = [item for item in internship_search_links(domain) if item.get("platform") == "Internshala"]
    if len(results) >= min_results:
        return results
    keywords = internship_keywords_for_domain(domain)
    for keyword in keywords:
        url = _internshala_url_from_keyword(keyword)
        if any(item["url"] == url for item in results):
            continue
        results.append(
            {
                "title": keyword.title() if "intern" in keyword.lower() else f"{keyword.title()} Intern",
                "platform": "Internshala",
                "url": url,
                "apply_link": url,
                "keyword": keyword,
            }
        )
        if len(results) >= min_results:
            break
    return results[: max(min_results, 3)]


def _domain_progression(domain: str) -> dict[str, list[str]]:
    return DOMAIN_PROGRESSIONS.get(_domain_profile_key(domain), GENERIC_PROGRESSIONS)


def _skill_known(user_skills: list[str], target_skill: str) -> bool:
    target_aliases = set(_group_aliases(target_skill) or [canonicalize_skill(target_skill)])
    normalized_user = set(_expand_synonyms(normalize_skill_list(user_skills)))
    return bool(target_aliases & normalized_user)


def _missing_stage_skills(user_skills: list[str], stage_skills: list[str]) -> list[str]:
    missing: list[str] = []
    for skill in stage_skills:
        canonical = canonicalize_skill(skill)
        if not canonical or _skill_known(user_skills, canonical):
            continue
        if canonical not in missing:
            missing.append(canonical)
    return missing


def _stage_coverage(user_skills: list[str], stage_skills: list[str]) -> float:
    if not stage_skills:
        return 0.0
    matched = sum(1 for skill in stage_skills if _skill_known(user_skills, skill))
    return matched / len(stage_skills)


def _infer_user_level(domain: str, user_skills: list[str]) -> str:
    progression = _domain_progression(domain)
    foundation = _stage_coverage(user_skills, progression.get("foundation", []))
    intermediate = _stage_coverage(user_skills, progression.get("intermediate", []))
    advanced = _stage_coverage(user_skills, progression.get("advanced", []))
    industry = _stage_coverage(user_skills, progression.get("industry", []))

    if industry >= 0.2 or advanced >= 0.4:
        return "Advanced"
    if intermediate >= 0.2 or foundation >= 0.4:
        return "Intermediate"
    return "Beginner"


def _career_path_next_steps(domain: str, user_level: str, recommended_skills: list[str], advanced_skills: list[str]) -> list[str]:
    primary = recommended_skills[:2] or ["core domain skills"]
    stretch = advanced_skills[:2] or recommended_skills[2:4] or ["advanced tooling"]
    domain_label = domain.lower()

    if user_level == "Beginner":
        return [
            f"Build one guided project using {', '.join(primary)} in {domain_label}.",
            f"Practice applying {', '.join(primary[:1])} through resume-ready mini case studies.",
            f"After fundamentals are solid, move into {', '.join(stretch[:2])}.",
        ]
    if user_level == "Intermediate":
        return [
            f"Build an end-to-end project combining {', '.join(primary)} for {domain_label} workflows.",
            f"Add production-oriented capabilities such as {', '.join(stretch[:2])}.",
            f"Prepare portfolio evidence and interview stories around measurable impact.",
        ]
    return [
        f"Specialize further in {', '.join(primary[:2])} for high-impact {domain_label} roles.",
        f"Develop industry-grade depth in {', '.join(stretch[:2])}.",
        "Target research, architecture, or platform-level projects to demonstrate advanced capability.",
    ]


def progressive_skill_recommendations(domain: str, user_skills: Iterable[str]) -> dict[str, object]:
    normalized_user_skills = normalize_skill_list(user_skills)
    progression = _domain_progression(domain)
    user_level = _infer_user_level(domain, normalized_user_skills)

    foundation_missing = _missing_stage_skills(normalized_user_skills, progression.get("foundation", []))
    intermediate_missing = _missing_stage_skills(normalized_user_skills, progression.get("intermediate", []))
    advanced_missing = _missing_stage_skills(normalized_user_skills, progression.get("advanced", []))
    industry_missing = _missing_stage_skills(normalized_user_skills, progression.get("industry", []))

    if user_level == "Beginner":
        recommended = (foundation_missing + intermediate_missing)[:5]
        advanced = (advanced_missing + industry_missing)[:5]
    elif user_level == "Intermediate":
        recommended = (intermediate_missing + advanced_missing)[:5]
        advanced = (industry_missing + advanced_missing)[:5]
    else:
        recommended = (advanced_missing + industry_missing)[:5]
        advanced = industry_missing[:5]

    if not recommended:
        recommended = (advanced_missing + industry_missing + intermediate_missing + foundation_missing)[:5]
    if not advanced:
        advanced = (industry_missing + advanced_missing + intermediate_missing)[:5]

    next_steps = _career_path_next_steps(domain, user_level, recommended, advanced)
    return {
        "recommended_domain": domain,
        "user_level": user_level,
        "recommended_skills": recommended,
        "advanced_skills": advanced,
        "career_path_next_steps": next_steps,
    }
