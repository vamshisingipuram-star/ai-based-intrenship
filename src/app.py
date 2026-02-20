from __future__ import annotations

import os
import io
import re
from collections import Counter

import pandas as pd
import logging

from flask import Flask, jsonify, render_template, request, send_file

from urllib.parse import quote_plus, urlparse
import time
from dataclasses import dataclass

from ml_model import (
    map_education_level,
    normalize_education,
    normalize_skills,
    predict_top_domains,
    predict_top_domains_json,
    predict_multi_label_domains_json,
    train_model,
)
from resume_intelligence import (
    ResumeProcessingError,
    parse_resume_text,
    resume_improvements,
    score_cv,
    extract_text_from_upload,
    extract_text_from_image_upload,
    ResumeInsights,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

DATA_PATH = os.path.join(BASE_DIR, "data", "AI-based Career Recommendation System.csv")

# Train once at startup
_df = pd.read_csv(DATA_PATH)
_model, _domain_skill_map = train_model(_df)


def _build_skill_keywords(df: pd.DataFrame) -> list[str]:
    skills_col = ""
    for col in df.columns:
        if "skill" in col.lower():
            skills_col = col
            break
    if not skills_col:
        return []
    raw_skills = df[skills_col].dropna().astype(str).tolist()
    tokens: list[str] = []
    for entry in raw_skills:
        parts = re.split(r"[,/;|]+", entry)
        for part in parts:
            cleaned = part.strip().lower()
            if cleaned and cleaned not in tokens:
                tokens.append(cleaned)
    return tokens


SKILL_KEYWORDS = _build_skill_keywords(_df)

PIPELINE_EXTRA_SKILLS = [
    "python",
    "java",
    "c++",
    "c",
    "javascript",
    "typescript",
    "html",
    "css",
    "react",
    "node.js",
    "node",
    "express",
    "flask",
    "django",
    "fastapi",
    "spring boot",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "power bi",
    "tableau",
    "excel",
    "machine learning",
    "deep learning",
    "nlp",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "pandas",
    "numpy",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "git",
    "github",
    "data structures",
    "algorithms",
    "oop",
    "rest api",
]


def _build_pipeline_skill_dictionary() -> list[str]:
    merged: list[str] = []
    for skill in SKILL_KEYWORDS:
        cleaned = (skill or "").strip().lower()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
    for domain_skills in _domain_skill_map.values():
        for skill in domain_skills:
            cleaned = (skill or "").strip().lower()
            if cleaned and cleaned not in merged:
                merged.append(cleaned)
    for skill in PIPELINE_EXTRA_SKILLS:
        cleaned = (skill or "").strip().lower()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
    return merged


PIPELINE_SKILL_DICTIONARY = _build_pipeline_skill_dictionary()

PIPELINE_TOKEN_STOPWORDS = {
    "and",
    "the",
    "with",
    "for",
    "from",
    "that",
    "this",
    "your",
    "you",
    "work",
    "project",
    "projects",
    "resume",
    "experience",
    "education",
    "objective",
    "summary",
    "name",
    "email",
    "phone",
    "india",
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PLATFORM_SOURCES = [
    {
        "name": "LinkedIn",
        "base_url": "https://www.linkedin.com/jobs/search/?keywords={query}",
    },
    {
        "name": "Internshala",
        "base_url": "https://internshala.com/internships/keywords-{query}",
    },
]

OPPORTUNITY_CACHE: dict[str, tuple[float, list[dict[str, str]]]] = {}
CACHE_TTL_SECONDS = 15 * 60

MARKET_DEMAND = {
    "Software Development": 0.85,
    "Web Development": 0.8,
    "Data Science": 0.78,
    "Embedded / VLSI": 0.6,
    "DevOps": 0.72,
    "Cybersecurity": 0.7,
    "Cloud Engineering": 0.76,
    "AI / ML": 0.82,
}

DOMAIN_EDU_RELEVANCE = {
    "Software Development": {"Undergraduate", "Postgraduate", "Diploma"},
    "Web Development": {"Undergraduate", "Diploma", "High School"},
    "Data Science": {"Undergraduate", "Postgraduate"},
    "Embedded / VLSI": {"Undergraduate", "Postgraduate"},
    "DevOps": {"Undergraduate", "Postgraduate"},
    "Cybersecurity": {"Undergraduate", "Postgraduate"},
    "Cloud Engineering": {"Undergraduate", "Postgraduate"},
    "AI / ML": {"Undergraduate", "Postgraduate"},
}

SPECIALIZATION_SIGNALS = {
    "Backend Engineering": ["java", "spring", "node", "api", "backend", "database", "sql"],
    "Frontend Engineering": ["react", "javascript", "css", "html", "frontend", "ui"],
    "Data & AI": ["python", "machine learning", "data science", "nlp", "analytics", "tensorflow", "pytorch"],
    "Cloud & DevOps": ["aws", "azure", "gcp", "devops", "docker", "kubernetes", "ci", "cd"],
    "Embedded Systems": ["embedded", "vlsi", "microcontroller", "verilog", "ece"],
    "Cybersecurity": ["security", "pentest", "networking", "soc", "malware"],
}

ORIENTATION_SIGNALS = {
    "Developer": ["java", "python", "javascript", "api", "backend", "frontend", "full stack", "fullstack"],
    "Data": ["data science", "analytics", "sql", "power bi", "tableau", "statistics"],
    "AI": ["machine learning", "deep learning", "nlp", "computer vision", "pytorch", "tensorflow"],
    "Business": ["product", "strategy", "marketing", "operations", "sales", "finance"],
}

MARKET_DEMAND_WEIGHT = 0.22

SKILL_DOMAIN_CLUSTERS = {
    "data_science": {
        "skills": ["python", "sql", "machine learning", "pandas", "numpy", "statistics"],
        "allowed_domains": [
            "Data Analyst",
            "Data Engineer",
            "Data Scientist",
            "Machine Learning Engineer",
            "Deep Learning Engineer",
            "NLP Engineer",
            "AI Specialist",
            "AI Researcher",
            "Biostatistician",
            "Research Analyst",
            "Research Scientist",
        ],
        "priority_domains": ["Data Analyst", "Data Engineer", "Data Scientist", "Machine Learning Engineer"],
        "fallback_domains": ["Data Analyst", "Data Scientist"],
        "domain_keywords": [
            "data scientist",
            "data analyst",
            "data engineer",
            "machine learning",
            "ai ",
            "ai/",
            "nlp",
            "deep learning",
            "biostatistician",
        ],
        "preferred_domains": ["data analyst", "data engineer", "data scientist", "machine learning engineer"],
        "label": "Data Science / Analytics",
    },
    "software_development": {
        "skills": ["java", "c++", "oop", "object oriented programming", "data structures", "spring"],
        "allowed_domains": [
            "Software Engineer",
            "Software Developer",
            "Backend Developer",
            "Full Stack Developer",
            "Front-end Developer",
            "Mobile Developer",
            "Automation Engineer",
            "DevOps Engineer",
            "Cloud Engineer",
        ],
        "priority_domains": ["Software Engineer", "Software Developer", "Backend Developer", "Full Stack Developer"],
        "fallback_domains": ["Software Engineer", "Software Developer"],
        "domain_keywords": [
            "software",
            "backend",
            "front-end",
            "frontend",
            "full stack",
            "mobile",
            "automation engineer",
            "devops",
            "cloud engineer",
        ],
        "preferred_domains": ["software engineer", "software developer", "backend developer", "full stack developer"],
        "label": "Software Development",
    },
    "ux_research_design": {
        "skills": ["user research", "wireframing", "figma", "usability testing"],
        "allowed_domains": ["UX Researcher", "UX Designer", "Graphic Designer", "Content Strategist"],
        "priority_domains": ["UX Researcher", "UX Designer", "Graphic Designer"],
        "fallback_domains": ["UX Designer", "UX Researcher"],
        "domain_keywords": ["ux designer", "ux researcher", "graphic designer", "content strategist"],
        "preferred_domains": ["ux researcher", "ux designer", "graphic designer"],
        "label": "UX Research / Design",
    },
}

CLUSTER_SKILL_LIBRARY = {
    "data_science": {
        "core": ["python", "sql", "basic statistics", "data visualization (tableau / power bi)"],
        "supporting": ["excel", "data cleaning", "pandas", "numpy", "business metrics"],
        "advanced": ["machine learning basics", "data modeling", "feature engineering"],
    },
    "software_development": {
        "core": ["java", "data structures", "algorithms", "object oriented programming"],
        "supporting": ["git", "apis", "debugging", "database basics", "testing"],
        "advanced": ["system design basics", "performance optimization", "secure coding"],
    },
    "ux_research_design": {
        "core": ["user research", "figma", "wireframing", "usability testing"],
        "supporting": ["information architecture", "interaction design", "design systems"],
        "advanced": ["a/b testing", "accessibility audits", "design strategy"],
    },
    "general_technical": {
        "core": ["problem solving", "programming fundamentals", "data literacy"],
        "supporting": ["version control", "project documentation", "communication"],
        "advanced": ["portfolio project architecture", "domain specialization", "interview readiness"],
    },
}

STRICT_DOMAIN_SKILL_MAPPING = {
    "data_science": {
        "core": ["sql", "python", "data visualization (power bi / tableau)", "statistics"],
        "tools": ["pandas", "excel", "power bi", "tableau"],
        "advanced": ["data modeling", "machine learning basics", "etl pipelines"],
    },
    "software_development": {
        "core": ["java / python / c++", "data structures", "object oriented programming", "git"],
        "tools": ["spring boot / express.js", "sql / mongodb", "postman", "pytest / junit"],
        "advanced": ["system design basics", "api security", "docker and ci/cd"],
    },
    "ux_research_design": {
        "core": ["user research", "wireframing", "figma", "usability testing"],
        "tools": ["figma components", "prototype testing tools", "design systems"],
        "advanced": ["accessibility audits", "a/b testing strategy", "product analytics for ux"],
    },
    "general_technical": {
        "core": ["programming fundamentals", "problem solving", "version control"],
        "tools": ["git", "debugging tools", "testing basics"],
        "advanced": ["system design basics", "portfolio engineering", "interview readiness"],
    },
}

SKILL_EXPANSION_RULES = {
    "node.js": {
        "core": ["express.js", "rest api design", "mongodb schema design", "react component architecture"],
        "tools": ["postman", "mongoose", "jwt authentication", "git branching"],
        "supporting": ["api security basics", "error handling patterns", "state management"],
        "advanced": ["redis caching", "dockerizing node services", "ci/cd for full stack apps"],
    },
    "node js": {
        "core": ["express.js", "rest api design", "mongodb schema design", "react component architecture"],
        "tools": ["postman", "mongoose", "jwt authentication", "git branching"],
        "supporting": ["api security basics", "error handling patterns", "state management"],
        "advanced": ["redis caching", "dockerizing node services", "ci/cd for full stack apps"],
    },
    "node": {
        "core": ["express.js", "rest api design", "mongodb schema design", "react component architecture"],
        "tools": ["postman", "mongoose", "jwt authentication", "git branching"],
        "supporting": ["api security basics", "error handling patterns", "state management"],
        "advanced": ["redis caching", "dockerizing node services", "ci/cd for full stack apps"],
    },
    "sql": {
        "core": ["advanced sql joins", "window functions", "basic statistics", "python for analysis"],
        "tools": ["power bi", "tableau", "pandas", "excel pivot tables"],
        "supporting": ["data cleaning", "data storytelling", "business metrics"],
        "advanced": ["data modeling", "etl pipelines", "machine learning basics"],
    },
    "python": {
        "core": ["python data structures", "object oriented programming", "sql integration", "api development basics"],
        "tools": ["pandas", "numpy", "fastapi", "pytest"],
        "supporting": ["debugging workflows", "version control practices", "documentation"],
        "advanced": ["asynchronous python", "performance profiling", "cloud deployment basics"],
    },
    "java": {
        "core": ["spring boot", "object oriented design", "data structures", "sql with jdbc/jpa"],
        "tools": ["maven", "junit", "postman", "git"],
        "supporting": ["api versioning", "secure coding", "logging and monitoring"],
        "advanced": ["microservices architecture", "docker and kubernetes basics", "system design"],
    },
    "figma": {
        "core": ["wireframing", "high-fidelity prototyping", "interaction design", "user research methods"],
        "tools": ["figma auto layout", "design systems", "maze usability testing", "hotjar insights"],
        "supporting": ["information architecture", "accessibility heuristics", "stakeholder communication"],
        "advanced": ["a/b testing strategy", "product analytics for ux", "design ops workflows"],
    },
}

CLUSTER_OVERRIDE_THRESHOLD = 0.34
DOMAIN_OVERLAP_MIN = 0.30
TECHNICAL_DOMAIN_HINTS = [
    "engineer",
    "developer",
    "data analyst",
    "data scientist",
    "data engineer",
    "devops",
    "cloud",
    "cybersecurity",
    "ai",
    "machine learning",
    "embedded",
    "automation",
]
NON_TECHNICAL_DOMAIN_HINTS = [
    "marketing",
    "content",
    "graphic",
    "ux",
    "project manager",
    "business analyst",
    "financial analyst",
]

INTERVIEW_QUESTION_BANK = {
    "software_development": {
        "technical": [
            ("Explain how hash tables work and typical time complexities.", "Discuss hashing, collisions, and O(1) average lookup."),
            ("What is the difference between a process and a thread?", "Cover memory space, scheduling, and context switching."),
            ("Explain REST and common HTTP methods.", "Describe CRUD mapping and statelessness."),
            ("What is a race condition and how do you prevent it?", "Mention locks, mutexes, atomic operations."),
            ("Explain Big-O, and analyze a simple loop with nested iteration.", "Provide asymptotic reasoning."),
            ("What is dependency injection and why is it useful?", "Testability and decoupling."),
            ("Describe how garbage collection works at a high level.", "Reference tracing and generations."),
            ("Explain ACID properties in databases.", "Atomicity, Consistency, Isolation, Durability."),
            ("What is an index in a database and when to use it?", "Speed vs write cost tradeoff."),
            ("Explain client-server architecture.", "Separation of concerns and request/response."),
        ],
        "coding": [
            ("Implement a function to detect duplicates in an array.", "Use a set for O(n) time."),
            ("Reverse a linked list.", "Iterative pointer reversal or recursion."),
            ("Find the first non-repeating character in a string.", "Frequency map + second pass."),
            ("Validate balanced parentheses.", "Use a stack."),
            ("Merge two sorted arrays.", "Two-pointer technique."),
        ],
        "behavioral": [
            ("Describe a time you debugged a tough issue.", "Emphasize methodical steps and outcome."),
            ("How do you prioritize tasks under a deadline?", "Discuss impact, effort, communication."),
            ("Tell me about a project you are proud of.", "Highlight role, challenges, measurable results."),
            ("Describe a time you learned a new tool quickly.", "Show learning strategy and application."),
            ("How do you handle feedback on your code?", "Focus on openness and iteration."),
        ],
    },
    "data_science": {
        "technical": [
            ("Explain bias-variance tradeoff.", "Discuss under/overfitting and model complexity."),
            ("What is the difference between precision and recall?", "Give scenarios for each."),
            ("How do you handle missing data?", "Imputation, deletion, model-based strategies."),
            ("Explain normalization vs standardization.", "When each is appropriate."),
            ("What is cross-validation?", "Purpose and common variants."),
            ("Describe logistic regression.", "Sigmoid, probability output, decision boundary."),
            ("What is overfitting and how to prevent it?", "Regularization, data, early stopping."),
            ("Explain feature engineering with an example.", "Transformations to improve signal."),
            ("What is a confusion matrix?", "Interpret TP, FP, FN, TN."),
            ("Explain PCA at a high level.", "Dimensionality reduction via variance."),
        ],
        "coding": [
            ("Compute mean, median, and mode from a list.", "Sort for median, count for mode."),
            ("Implement train-test split.", "Random shuffle and split ratio."),
            ("Compute RMSE for predictions.", "Square error, mean, square root."),
            ("Find top-k frequent elements.", "Use a hash map and heap."),
            ("Implement k-nearest neighbors prediction.", "Distance, sort, majority vote."),
        ],
        "behavioral": [
            ("Describe a data project where you derived insights.", "Problem, approach, impact."),
            ("How do you validate your model results?", "Metrics and sanity checks."),
            ("Tell me about a time you dealt with messy data.", "Cleaning steps and tradeoffs."),
            ("How do you explain model outputs to non-technical stakeholders?", "Simple language and visuals."),
            ("Describe a time your analysis was challenged.", "How you responded and improved."),
        ],
    },
    "web_development": {
        "technical": [
            ("Explain how the DOM works.", "Tree structure and manipulation."),
            ("What is CORS and why does it matter?", "Security model and headers."),
            ("Explain the difference between SSR and CSR.", "Tradeoffs and use cases."),
            ("What is event bubbling?", "Propagation and stopPropagation."),
            ("Explain how CSS specificity works.", "Inline vs class vs id."),
            ("What are HTTP status codes 200, 400, 500?", "Success, client error, server error."),
            ("Explain localStorage vs sessionStorage.", "Persistence and scope."),
            ("What is a REST API?", "Resource-based design."),
            ("Explain responsive design principles.", "Media queries and flexible layouts."),
            ("What is a service worker?", "Caching and offline support."),
        ],
        "coding": [
            ("Build a debounce function.", "Use timers and closures."),
            ("Validate an email input.", "Regex or simple checks."),
            ("Implement a simple router with path matching.", "Map paths to handlers."),
            ("Flatten a nested array.", "Recursion or stack."),
            ("Find the longest word in a sentence.", "Split and track max."),
        ],
        "behavioral": [
            ("Describe a UI bug you fixed.", "Reproduction, root cause, fix."),
            ("How do you collaborate with designers?", "Translate designs to implementation."),
            ("Tell me about a feature you shipped.", "Scope, constraints, testing."),
            ("How do you handle conflicting requirements?", "Clarify and prioritize."),
            ("Describe a time you improved performance.", "Measurement and optimization."),
        ],
    },
    "general_technical": {
        "technical": [
            ("Explain the difference between stack and heap.", "Memory allocation and lifetime."),
            ("What is a compiler vs interpreter?", "Execution model differences."),
            ("Explain basic networking: DNS and HTTP.", "Name resolution and request flow."),
            ("What is a database index?", "Performance tradeoffs."),
            ("Explain Big-O notation.", "Growth rate reasoning."),
            ("What is version control used for?", "Collaboration and history."),
            ("Explain a simple client-server interaction.", "Request and response."),
            ("What is a unit test?", "Small, isolated testing."),
            ("Explain common data structures.", "Array, list, stack, queue."),
            ("What is an API?", "Interface for communication."),
        ],
        "coding": [
            ("Reverse a string.", "Two pointers or built-ins."),
            ("Check if a string is a palindrome.", "Two pointers."),
            ("Find the maximum in an array.", "Single pass."),
            ("Count character frequency in a string.", "Hash map."),
            ("Compute factorial iteratively.", "Loop accumulation."),
        ],
        "behavioral": [
            ("Describe a time you solved a tricky problem.", "Approach and outcome."),
            ("How do you learn a new technology?", "Plan and practice."),
            ("Tell me about teamwork in a project.", "Role and collaboration."),
            ("Describe a time you missed a deadline.", "What you changed."),
            ("How do you handle ambiguity?", "Clarify and iterate."),
        ],
    },
}

GROWTH_POTENTIAL = {
    "Software Development": 0.8,
    "Web Development": 0.75,
    "Data Science": 0.78,
    "Embedded / VLSI": 0.65,
    "DevOps": 0.76,
    "Cybersecurity": 0.8,
    "Cloud Engineering": 0.82,
    "AI / ML": 0.86,
}

TREND_INSIGHTS = {
    "Software Development": ("Stable", "Demand remains steady with consistent internship pipelines across industries."),
    "Web Development": ("Stable", "Hiring remains steady for web roles with ongoing product development demand."),
    "Data Science": ("Growing", "Growth is supported by expanding analytics adoption across sectors."),
    "Embedded / VLSI": ("Emerging", "Specialized demand is increasing with hardware and IoT expansion."),
    "DevOps": ("Growing", "Platform reliability initiatives continue to drive DevOps intern demand."),
    "Cybersecurity": ("Growing", "Security priorities are elevating demand for early-career talent."),
    "Cloud Engineering": ("Growing", "Cloud migration programs are expanding internship opportunities."),
    "AI / ML": ("Emerging", "Rapid experimentation and AI adoption are creating new internship tracks."),
}

RESOURCE_BASE_URLS = {
    "YouTube": "https://www.youtube.com/results?search_query={query}",
    "Coursera": "https://www.coursera.org/search?query={query}",
    "Udemy": "https://www.udemy.com/courses/search/?q={query}",
    "edX": "https://www.edx.org/search?q={query}",
}

DOMAIN_MENTOR_DATA = {
    "Software Development": {
        "skills": {
            "core": [
                "data structures",
                "algorithms",
                "object oriented programming",
                "problem solving",
                "software design basics",
            ],
            "tools": ["git", "debugging", "unit testing", "ci/cd basics", "linux basics"],
            "supporting": ["software development lifecycle", "requirements basics", "api basics", "documentation"],
            "soft": ["communication", "team collaboration", "time management", "ownership"],
            "advanced": ["system design basics", "api design", "performance optimization", "secure coding"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "programming basics",
                "control flow",
                "data types",
                "complexity basics",
                "error handling",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "data structures",
                "algorithms",
                "oop",
                "design patterns basics",
                "software architecture basics",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "git workflows",
                "testing",
                "build tools",
                "debugging",
                "code review practices",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "system design basics",
                "api contracts",
                "performance tuning",
                "concurrency basics",
                "secure coding practices",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "end-to-end apps",
                "code reviews",
                "documentation",
                "deployment",
                "monitoring basics",
            ],
        },
        "learning_path": {
            "Beginner": ["programming basics", "oop fundamentals", "simple console apps"],
            "Intermediate": ["data structures", "testing", "debugging", "small services"],
            "Advanced": ["system design basics", "scalability patterns", "performance tuning"],
        },
        "projects": {
            "Beginner": "CLI task manager with file storage and unit tests.",
            "Intermediate": "REST API for a library system with authentication and tests.",
            "Advanced": "Microservice for order processing with caching and metrics.",
            "Industry-Level": "Production-ready service with CI/CD, monitoring, and documentation.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Programming fundamentals full course", "platform": "YouTube", "query": "programming fundamentals full course"},
                {"title": "Object oriented programming basics", "platform": "YouTube", "query": "object oriented programming basics"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "Data structures and algorithms", "platform": "YouTube", "query": "data structures and algorithms full course"},
                {"title": "Design patterns overview", "platform": "YouTube", "query": "software design patterns overview"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Git and GitHub for beginners", "platform": "YouTube", "query": "git github for beginners"},
                {"title": "Unit testing fundamentals", "platform": "YouTube", "query": "unit testing fundamentals"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "System design basics", "platform": "YouTube", "query": "system design basics for beginners"},
                {"title": "API design best practices", "platform": "YouTube", "query": "api design best practices"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Build and deploy a full stack app", "platform": "YouTube", "query": "build and deploy full stack app"},
                {"title": "CI/CD pipeline basics", "platform": "YouTube", "query": "ci cd pipeline basics"},
            ],
        },
    },
    "Web Development": {
        "skills": {
            "core": ["html", "css", "javascript", "dom", "responsive design"],
            "tools": ["git", "browser devtools", "react", "node.js", "rest apis"],
            "supporting": ["http basics", "web accessibility basics", "seo basics", "design principles"],
            "soft": ["communication", "collaboration", "attention to detail", "problem solving"],
            "advanced": ["web performance", "accessibility", "security basics", "testing"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "html",
                "css basics",
                "javascript basics",
                "responsive layouts",
                "web fundamentals",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "dom manipulation",
                "async javascript",
                "http basics",
                "forms",
                "browser storage",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "react fundamentals",
                "node.js basics",
                "api integration",
                "git",
                "routing basics",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "performance optimization",
                "accessibility",
                "testing",
                "security basics",
                "state management",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "full stack app",
                "deployment",
                "analytics",
                "maintainability",
                "observability basics",
            ],
        },
        "learning_path": {
            "Beginner": ["html/css", "javascript basics", "responsive pages"],
            "Intermediate": ["react basics", "api integration", "state management"],
            "Advanced": ["performance", "testing", "security", "deployment"],
        },
        "projects": {
            "Beginner": "Responsive portfolio website with a contact form.",
            "Intermediate": "Single-page app consuming a public API with search and filters.",
            "Advanced": "Full stack app with authentication and role-based access.",
            "Industry-Level": "Production-ready web app with monitoring, CI/CD, and accessibility audit.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "HTML CSS JavaScript full course", "platform": "YouTube", "query": "html css javascript full course"},
                {"title": "Responsive web design", "platform": "YouTube", "query": "responsive web design tutorial"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "JavaScript DOM and async", "platform": "YouTube", "query": "javascript dom async tutorial"},
                {"title": "HTTP and REST basics", "platform": "YouTube", "query": "http rest api basics"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "React crash course", "platform": "YouTube", "query": "react crash course"},
                {"title": "Node.js and Express", "platform": "YouTube", "query": "node js express tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Web performance optimization", "platform": "YouTube", "query": "web performance optimization"},
                {"title": "Web accessibility basics", "platform": "YouTube", "query": "web accessibility basics"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Deploy a full stack app", "platform": "YouTube", "query": "deploy full stack app"},
                {"title": "Testing React apps", "platform": "YouTube", "query": "testing react apps"},
            ],
        },
    },
    "Data Science": {
        "skills": {
            "core": ["python", "statistics", "data wrangling", "exploratory data analysis", "sql"],
            "tools": ["pandas", "numpy", "matplotlib", "scikit-learn", "jupyter"],
            "supporting": ["data storytelling", "business metrics", "experiment design", "data ethics"],
            "soft": ["critical thinking", "communication", "storytelling", "business understanding"],
            "advanced": ["feature engineering", "model evaluation", "time series", "deployment basics"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "python basics",
                "statistics basics",
                "data types",
                "sql basics",
                "data literacy",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "data cleaning",
                "eda",
                "visualization",
                "regression/classification",
                "data validation",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "pandas",
                "scikit-learn",
                "notebooks",
                "dashboard basics",
                "versioned datasets",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "feature engineering",
                "model tuning",
                "time series",
                "ml pipelines",
                "model interpretability",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "end-to-end analysis",
                "business insights",
                "deployment basics",
                "monitoring metrics",
            ],
        },
        "learning_path": {
            "Beginner": ["python + sql", "stats basics", "cleaning data"],
            "Intermediate": ["ml basics", "visualization", "model evaluation"],
            "Advanced": ["tuning", "time series", "ml pipelines"],
        },
        "projects": {
            "Beginner": "EDA report on a public dataset with charts and insights.",
            "Intermediate": "Predictive model with evaluation and feature importance.",
            "Advanced": "Time series forecasting with backtesting and error analysis.",
            "Industry-Level": "End-to-end pipeline with data ingestion, model, and dashboard.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Python for data science", "platform": "YouTube", "query": "python for data science full course"},
                {"title": "Statistics for data science", "platform": "YouTube", "query": "statistics for data science"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "EDA and visualization", "platform": "YouTube", "query": "exploratory data analysis tutorial"},
                {"title": "ML basics with scikit-learn", "platform": "YouTube", "query": "machine learning scikit learn tutorial"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Pandas full course", "platform": "YouTube", "query": "pandas full course"},
                {"title": "Data science with Jupyter", "platform": "YouTube", "query": "jupyter notebook data science tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Feature engineering", "platform": "YouTube", "query": "feature engineering tutorial"},
                {"title": "Time series forecasting", "platform": "YouTube", "query": "time series forecasting tutorial"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Data science project end to end", "platform": "YouTube", "query": "data science project end to end"},
                {"title": "Deploying ML models basics", "platform": "YouTube", "query": "deploying machine learning models basics"},
            ],
        },
    },
    "Embedded / VLSI": {
        "skills": {
            "core": ["c programming", "digital electronics", "microcontrollers", "computer architecture"],
            "tools": ["embedded c", "verilog", "logic analyzers", "oscilloscope basics", "rtos basics"],
            "supporting": ["pcb basics", "communication protocols", "datasheet reading", "debugging mindset"],
            "soft": ["problem solving", "precision", "documentation", "teamwork"],
            "advanced": ["fpga basics", "hardware verification", "low power design", "signal integrity"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "c programming",
                "digital logic",
                "basic circuits",
                "number systems",
                "microcontroller basics",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "microcontroller programming",
                "interfaces",
                "timers/interrupts",
                "memory mapping",
                "peripheral configuration",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "embedded toolchains",
                "debugging",
                "verilog basics",
                "serial protocols",
                "test benches",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "rtos",
                "fpga basics",
                "hardware verification",
                "low power design",
                "signal integrity",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "device firmware",
                "hardware integration",
                "testing",
                "production validation",
                "field updates",
            ],
        },
        "learning_path": {
            "Beginner": ["c basics", "digital logic", "simple microcontroller projects"],
            "Intermediate": ["peripherals", "communication protocols", "embedded debugging"],
            "Advanced": ["rtos", "fpga basics", "verification"],
        },
        "projects": {
            "Beginner": "Sensor data logger on a microcontroller.",
            "Intermediate": "UART/I2C communication project with a display.",
            "Advanced": "RTOS-based task scheduler with power management.",
            "Industry-Level": "Firmware for an IoT device with OTA update flow.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "C programming for embedded", "platform": "YouTube", "query": "c programming for embedded systems"},
                {"title": "Digital electronics basics", "platform": "YouTube", "query": "digital electronics basics"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "Microcontroller programming", "platform": "YouTube", "query": "microcontroller programming tutorial"},
                {"title": "Embedded systems interrupts", "platform": "YouTube", "query": "embedded systems interrupts tutorial"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Embedded debugging basics", "platform": "YouTube", "query": "embedded debugging basics"},
                {"title": "Verilog basics", "platform": "YouTube", "query": "verilog basics tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "RTOS basics", "platform": "YouTube", "query": "rtos basics tutorial"},
                {"title": "FPGA introduction", "platform": "YouTube", "query": "fpga introduction"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Build an IoT device", "platform": "YouTube", "query": "build iot device tutorial"},
                {"title": "Embedded firmware project", "platform": "YouTube", "query": "embedded firmware project"},
            ],
        },
    },
    "DevOps": {
        "skills": {
            "core": ["linux", "networking basics", "scripting", "ci/cd", "monitoring"],
            "tools": ["docker", "kubernetes", "git", "terraform basics", "cloud basics"],
            "supporting": ["infrastructure basics", "incident management", "cost awareness", "documentation"],
            "soft": ["collaboration", "incident communication", "ownership", "prioritization"],
            "advanced": ["site reliability", "observability", "security hardening", "scaling strategies"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "linux basics",
                "shell scripting",
                "networking basics",
                "process management",
                "permissions and users",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "ci/cd pipelines",
                "version control",
                "infrastructure basics",
                "configuration management",
                "reliability basics",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "docker",
                "kubernetes basics",
                "iac basics",
                "artifact registries",
                "logging basics",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "monitoring/alerting",
                "sre practices",
                "security",
                "performance tuning",
                "capacity planning",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "deployments",
                "incident response",
                "scaling",
                "disaster recovery",
                "service level objectives",
            ],
        },
        "learning_path": {
            "Beginner": ["linux + scripting", "git", "basic networking"],
            "Intermediate": ["docker", "ci/cd", "cloud basics"],
            "Advanced": ["kubernetes", "observability", "security"],
        },
        "projects": {
            "Beginner": "Automate server setup with shell scripts.",
            "Intermediate": "CI/CD pipeline for a web app using Docker.",
            "Advanced": "Kubernetes deployment with monitoring and autoscaling.",
            "Industry-Level": "IaC for multi-env setup with alerts and runbooks.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Linux for beginners", "platform": "YouTube", "query": "linux for beginners full course"},
                {"title": "Networking basics", "platform": "YouTube", "query": "computer networking basics"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "CI/CD pipeline basics", "platform": "YouTube", "query": "ci cd pipeline tutorial"},
                {"title": "Git workflows", "platform": "YouTube", "query": "git workflow tutorial"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Docker for beginners", "platform": "YouTube", "query": "docker for beginners"},
                {"title": "Kubernetes basics", "platform": "YouTube", "query": "kubernetes basics tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Monitoring and observability", "platform": "YouTube", "query": "monitoring observability tutorial"},
                {"title": "DevOps security basics", "platform": "YouTube", "query": "devops security basics"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Build a CI/CD pipeline project", "platform": "YouTube", "query": "build ci cd pipeline project"},
                {"title": "Kubernetes deployment project", "platform": "YouTube", "query": "kubernetes deployment project"},
            ],
        },
    },
    "Cybersecurity": {
        "skills": {
            "core": ["networking", "linux basics", "security fundamentals", "risk basics", "scripting"],
            "tools": ["wireshark", "nmap", "burp suite basics", "splunk basics", "siem basics"],
            "supporting": ["web basics", "os fundamentals", "log analysis basics", "compliance basics"],
            "soft": ["analytical thinking", "documentation", "attention to detail", "ethics"],
            "advanced": ["threat modeling", "incident response", "malware basics", "cloud security"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "networking",
                "linux basics",
                "security principles",
                "identity basics",
                "threat landscape overview",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "vulnerabilities",
                "authentication",
                "encryption basics",
                "web security basics",
                "access control models",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "wireshark",
                "nmap",
                "burp suite basics",
                "siem basics",
                "log analysis",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "incident response",
                "threat modeling",
                "cloud security basics",
                "malware analysis basics",
                "security automation",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "security audits",
                "log analysis",
                "hardening",
                "security monitoring",
                "compliance reporting",
            ],
        },
        "learning_path": {
            "Beginner": ["networking + linux", "security basics", "simple labs"],
            "Intermediate": ["web security basics", "tool practice", "log analysis"],
            "Advanced": ["threat modeling", "incident response", "cloud security"],
        },
        "projects": {
            "Beginner": "Home lab: scan and document basic vulnerabilities.",
            "Intermediate": "Web app security assessment with a report.",
            "Advanced": "SIEM log analysis and alerting rules.",
            "Industry-Level": "Incident response simulation with playbooks and metrics.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Cybersecurity fundamentals", "platform": "YouTube", "query": "cybersecurity fundamentals full course"},
                {"title": "Networking for security", "platform": "YouTube", "query": "networking for cybersecurity"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "Web security basics", "platform": "YouTube", "query": "web security basics tutorial"},
                {"title": "Encryption basics", "platform": "YouTube", "query": "encryption basics tutorial"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Wireshark tutorial", "platform": "YouTube", "query": "wireshark tutorial"},
                {"title": "Nmap tutorial", "platform": "YouTube", "query": "nmap tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Incident response basics", "platform": "YouTube", "query": "incident response basics"},
                {"title": "Threat modeling tutorial", "platform": "YouTube", "query": "threat modeling tutorial"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "SIEM log analysis", "platform": "YouTube", "query": "siem log analysis tutorial"},
                {"title": "Security hardening project", "platform": "YouTube", "query": "security hardening project"},
            ],
        },
    },
    "Cloud Engineering": {
        "skills": {
            "core": ["cloud fundamentals", "networking", "linux", "security basics", "scripting"],
            "tools": ["aws/azure/gcp basics", "iam", "terraform basics", "docker", "monitoring"],
            "supporting": ["architecture basics", "cost awareness", "compliance basics", "documentation"],
            "soft": ["communication", "documentation", "prioritization", "problem solving"],
            "advanced": ["cloud architecture", "cost optimization", "resilience", "automation"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "cloud basics",
                "networking",
                "linux",
                "security basics",
                "identity basics",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "iam",
                "storage",
                "compute",
                "network services",
                "logging basics",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "terraform basics",
                "docker",
                "monitoring basics",
                "cloud cli tools",
                "policy management",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "architecture patterns",
                "cost optimization",
                "resilience",
                "automation",
                "security hardening",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "cloud deployments",
                "automation",
                "security controls",
                "observability",
                "disaster recovery",
            ],
        },
        "learning_path": {
            "Beginner": ["cloud fundamentals", "core services", "basic networking"],
            "Intermediate": ["terraform + docker", "iam", "monitoring"],
            "Advanced": ["architecture", "resilience", "cost management"],
        },
        "projects": {
            "Beginner": "Deploy a static website with CDN and basic security.",
            "Intermediate": "Containerized app deployment with CI/CD.",
            "Advanced": "Multi-tier architecture with autoscaling and monitoring.",
            "Industry-Level": "Infrastructure as code for multi-environment deployment.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Cloud computing basics", "platform": "YouTube", "query": "cloud computing basics full course"},
                {"title": "Linux and networking basics", "platform": "YouTube", "query": "linux networking basics"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "Cloud IAM basics", "platform": "YouTube", "query": "cloud iam basics"},
                {"title": "Storage and compute services", "platform": "YouTube", "query": "cloud storage compute services"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Terraform basics", "platform": "YouTube", "query": "terraform basics tutorial"},
                {"title": "Docker for cloud", "platform": "YouTube", "query": "docker for cloud deployments"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Cloud architecture patterns", "platform": "YouTube", "query": "cloud architecture patterns"},
                {"title": "Cost optimization in cloud", "platform": "YouTube", "query": "cloud cost optimization"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Deploy multi-tier app", "platform": "YouTube", "query": "deploy multi tier app cloud"},
                {"title": "Cloud automation project", "platform": "YouTube", "query": "cloud automation project"},
            ],
        },
    },
    "AI / ML": {
        "skills": {
            "core": ["python", "linear algebra", "probability", "machine learning basics", "data preprocessing"],
            "tools": ["numpy", "pandas", "scikit-learn", "pytorch/tensorflow", "jupyter"],
            "supporting": ["data ethics", "experiment tracking basics", "sql basics", "model interpretability"],
            "soft": ["analytical thinking", "communication", "experimentation mindset", "ethics"],
            "advanced": ["deep learning", "model deployment", "nlp/cv basics", "mlops basics"],
        },
        "roadmap": {
            "Stage 1 \u2013 Foundations": [
                "python",
                "math for ml",
                "data preprocessing",
                "data visualization basics",
                "probability basics",
            ],
            "Stage 2 \u2013 Core Concepts": [
                "supervised learning",
                "unsupervised learning",
                "model evaluation",
                "feature engineering basics",
                "overfitting/underfitting",
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                "scikit-learn",
                "pytorch/tensorflow",
                "experiment tracking",
                "model serialization",
                "notebook workflows",
            ],
            "Stage 4 \u2013 Advanced Topics": [
                "deep learning",
                "nlp/cv basics",
                "mlops basics",
                "model interpretability",
                "data drift detection",
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                "end-to-end model",
                "deployment",
                "monitoring",
                "model governance",
                "retraining strategy",
            ],
        },
        "learning_path": {
            "Beginner": ["python + math basics", "ml fundamentals", "simple models"],
            "Intermediate": ["feature engineering", "model evaluation", "scikit-learn"],
            "Advanced": ["deep learning", "deployment", "mlops"],
        },
        "projects": {
            "Beginner": "Build a classification model on a clean dataset.",
            "Intermediate": "Feature engineering and model comparison study.",
            "Advanced": "Deep learning model for images or text.",
            "Industry-Level": "Deploy an ML model with monitoring and retraining plan.",
        },
        "resources": {
            "Stage 1 \u2013 Foundations": [
                {"title": "Math for machine learning", "platform": "YouTube", "query": "math for machine learning full course"},
                {"title": "Python for machine learning", "platform": "YouTube", "query": "python for machine learning tutorial"},
            ],
            "Stage 2 \u2013 Core Concepts": [
                {"title": "Machine learning basics", "platform": "YouTube", "query": "machine learning basics full course"},
                {"title": "Model evaluation metrics", "platform": "YouTube", "query": "model evaluation metrics tutorial"},
            ],
            "Stage 3 \u2013 Tools & Frameworks": [
                {"title": "Scikit-learn full course", "platform": "YouTube", "query": "scikit learn full course"},
                {"title": "PyTorch basics", "platform": "YouTube", "query": "pytorch basics tutorial"},
            ],
            "Stage 4 \u2013 Advanced Topics": [
                {"title": "Deep learning course", "platform": "YouTube", "query": "deep learning full course"},
                {"title": "MLOps basics", "platform": "YouTube", "query": "mlops basics"},
            ],
            "Stage 5 \u2013 Industry-Level & Deployment": [
                {"title": "Deploy ML model", "platform": "YouTube", "query": "deploy machine learning model"},
                {"title": "End to end ML project", "platform": "YouTube", "query": "end to end machine learning project"},
            ],
        },
    },
}


@dataclass
class ProfileVector:
    education_level: str
    maturity: str
    orientation: str
    experience_tier: str
    skill_density: str
    specialization: str
    specialization_depth: str
    intent_summary: str


def _clean_text(value: str) -> str:
    return (value or "").strip()


def _standardize_skills(skills: str) -> list[str]:
    raw_skills = normalize_skills(skills)
    synonym_map = {
        "ml": "machine learning",
        "nlp": "natural language processing",
        "ai": "artificial intelligence",
        "js": "javascript",
        "py": "python",
    }
    standardized = []
    for skill in raw_skills:
        normalized = synonym_map.get(skill, skill)
        if normalized and normalized not in standardized:
            standardized.append(normalized)
    return standardized


def _normalize_skill_list(skills: list[str]) -> list[str]:
    normalized = []
    for skill in skills:
        cleaned = (skill or "").strip().lower()
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


def _skill_matches(user_skill: str, target_skill: str) -> bool:
    user = (user_skill or "").strip().lower()
    target = (target_skill or "").strip().lower()
    if not user or not target:
        return False
    return user == target or user in target or target in user


def _cluster_match_info(skills: list[str]) -> tuple[str, float, dict[str, float]]:
    if not skills:
        return "", 0.0, {}
    scores: dict[str, float] = {}
    for cluster_key, cluster in SKILL_DOMAIN_CLUSTERS.items():
        cluster_skills = cluster.get("skills", [])
        hits = 0
        user_hits = 0
        for cluster_skill in cluster_skills:
            if any(_skill_matches(user_skill, cluster_skill) for user_skill in skills):
                hits += 1
        for user_skill in skills:
            if any(_skill_matches(user_skill, cluster_skill) for cluster_skill in cluster_skills):
                user_hits += 1
        cluster_coverage = hits / max(1, len(cluster_skills))
        user_coverage = user_hits / max(1, len(skills))
        scores[cluster_key] = max(cluster_coverage, user_coverage)
    dominant = max(scores.items(), key=lambda item: item[1]) if scores else ("", 0.0)
    return dominant[0], dominant[1], scores


def _domain_cluster_relevance(domain: str, cluster_key: str) -> float:
    if not cluster_key:
        return 0.0
    cluster = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {})
    keywords = cluster.get("domain_keywords", [])
    domain_text = f" {domain.lower()} "
    for keyword in keywords:
        if keyword in domain_text:
            return 1.0
    return 0.0


def _preferred_domain_boost(domain: str, cluster_key: str) -> float:
    cluster = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {})
    preferred = cluster.get("preferred_domains", [])
    domain_text = domain.lower()
    for keyword in preferred:
        if keyword in domain_text:
            return 1.0
    return 0.0


def _domain_matches_label(domain: str, label: str) -> bool:
    domain_text = (domain or "").strip().lower()
    label_text = (label or "").strip().lower()
    return domain_text == label_text or label_text in domain_text or domain_text in label_text


def _filter_domains_by_cluster(ranked: list[dict[str, float]], cluster_key: str) -> list[dict[str, float]]:
    cluster = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {})
    allowed = cluster.get("allowed_domains", [])
    if not ranked or not allowed:
        return ranked
    allowed_ranked = [
        row for row in ranked if any(_domain_matches_label(row["domain"], label) for label in allowed)
    ]
    if not allowed_ranked:
        return []

    priorities = cluster.get("priority_domains", [])
    for row in allowed_ranked:
        row["cluster_priority"] = 0.0
        for idx, label in enumerate(priorities):
            if _domain_matches_label(row["domain"], label):
                row["cluster_priority"] = max(row["cluster_priority"], 1.0 - (0.1 * idx))
    allowed_ranked.sort(
        key=lambda x: (x.get("cluster_priority", 0.0), x["user_overlap_ratio"], x["final_score"]),
        reverse=True,
    )
    return allowed_ranked


def _choose_cluster_fallback_domain(
    ranked: list[dict[str, float]],
    cluster_key: str,
    domain_skill_map: dict[str, list[str]],
) -> str:
    cluster = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {})
    fallback_domains = cluster.get("fallback_domains", [])
    available = {domain.lower(): domain for domain in domain_skill_map.keys()}
    for label in fallback_domains:
        label_lower = label.lower()
        if label_lower in available:
            return available[label_lower]
        for candidate_lower, candidate in available.items():
            if label_lower in candidate_lower:
                return candidate
    if ranked:
        return ranked[0]["domain"]
    return next(iter(domain_skill_map.keys()), "Software Engineer")


def _resolve_cluster_from_domain(domain: str) -> str:
    for cluster_key, cluster in SKILL_DOMAIN_CLUSTERS.items():
        allowed = cluster.get("allowed_domains", [])
        if any(_domain_matches_label(domain, label) for label in allowed):
            return cluster_key
        if _domain_cluster_relevance(domain, cluster_key) > 0:
            return cluster_key
    return "general_technical"


def _interview_module(domain: str) -> dict[str, list[dict[str, str]]]:
    cluster_key = _resolve_cluster_from_domain(domain)
    bank = INTERVIEW_QUESTION_BANK.get(cluster_key, INTERVIEW_QUESTION_BANK["general_technical"])
    technical = [
        {"question": q, "guidance": a} for q, a in bank.get("technical", [])[:10]
    ]
    coding = [
        {"question": q, "guidance": a} for q, a in bank.get("coding", [])[:5]
    ]
    behavioral = [
        {"question": q, "guidance": a} for q, a in bank.get("behavioral", [])[:5]
    ]
    return {
        "technical_questions": technical,
        "coding_problems": coding,
        "behavioral_questions": behavioral,
    }


def _is_technical_domain(domain: str) -> bool:
    domain_text = (domain or "").lower()
    if any(hint in domain_text for hint in NON_TECHNICAL_DOMAIN_HINTS):
        return False
    return any(hint in domain_text for hint in TECHNICAL_DOMAIN_HINTS)


def _user_skill_overlap_ratio(domain_skill_map: dict[str, list[str]], domain: str, skills: list[str]) -> float:
    if not skills:
        return 0.0
    domain_skills = domain_skill_map.get(domain, [])
    if not domain_skills:
        return 0.0
    matched = 0
    for user_skill in skills:
        if any(_skill_matches(user_skill, required_skill) for required_skill in domain_skills):
            matched += 1
    return matched / max(1, len(skills))


def _skill_match_score(
    domain_skill_map: dict[str, list[str]], domain: str, skills: list[str], top_n: int = 15
) -> dict[str, object]:
    required_skills = domain_skill_map.get(domain, [])[:top_n]
    matched: list[str] = []
    missing: list[str] = []
    for required_skill in required_skills:
        if any(_skill_matches(user_skill, required_skill) for user_skill in skills):
            matched.append(required_skill)
        else:
            missing.append(required_skill)
    if not required_skills:
        score = 0
    else:
        score = int(round((len(matched) / max(1, len(required_skills))) * 100))
    return {
        "match_score": score,
        "matched_skills": matched,
        "missing_skills": missing,
        "summary": f"You match {score}% of required skills for this domain.",
    }


def _resource_link(platform: str, query: str) -> str:
    base = RESOURCE_BASE_URLS.get(platform)
    if not base:
        return ""
    return base.format(query=quote_plus(query))


def _mentor_skill_gap(domain: str, user_skills: list[str]) -> dict[str, list[str]]:
    domain_info = DOMAIN_MENTOR_DATA.get(domain)
    if not domain_info:
        cluster_defaults = CLUSTER_SKILL_LIBRARY.get("general_technical", {})
        return {
            "core": cluster_defaults.get("core", ["problem solving", "programming fundamentals", "data literacy"])[:3],
            "tools": ["git workflows", "debugging tools", "unit testing"],
            "supporting": ["technical documentation", "requirements analysis", "collaboration practices"],
            "soft": ["communication", "teamwork", "time management"],
            "advanced": cluster_defaults.get("advanced", ["portfolio architecture", "domain specialization", "interview readiness"])[:3],
        }
    skill_profile = domain_info.get("skills", {})
    user_set = set(_normalize_skill_list(user_skills))

    def missing(skills: list[str]) -> list[str]:
        return [s for s in skills if s.lower() not in user_set]

    def ensure_non_empty(key: str) -> list[str]:
        items = skill_profile.get(key, [])
        gaps = missing(items)
        if len(gaps) >= 3:
            return gaps
        # If gaps are fewer than 3, add more growth skills from the same category.
        remaining = [s for s in items if s not in gaps]
        combined = gaps + remaining
        if len(combined) >= 3:
            return combined[:3]
        # Final fallback: ensure at least 3 items.
        fallback = items[:3] if items else ["keep strengthening core practices"]
        return (combined + fallback)[:3]

    return {
        "core": ensure_non_empty("core"),
        "tools": ensure_non_empty("tools"),
        "supporting": ensure_non_empty("supporting"),
        "soft": ensure_non_empty("soft"),
        "advanced": ensure_non_empty("advanced"),
    }


def _mentor_resources(domain: str) -> dict[str, list[dict[str, str]]]:
    domain_info = DOMAIN_MENTOR_DATA.get(domain)
    if not domain_info:
        return {}
    resources = {}
    for stage, items in domain_info.get("resources", {}).items():
        formatted = []
        for item in items:
            raw_query = item.get("query", "")
            query = raw_query or f"{domain} {stage}"
            if "full course" not in query.lower():
                query = f"{query} full course"
            link = _resource_link("YouTube", query)
            formatted.append(
                {
                    "title": item.get("title", ""),
                    "platform": "YouTube",
                    "link": link,
                }
            )
        if len(formatted) < 2:
            formatted.append(
                {
                    "title": f"{domain} {stage} full course",
                    "platform": "YouTube",
                    "link": _resource_link("YouTube", f"{domain} {stage} full course"),
                }
            )
        resources[stage] = formatted[:2]
    return resources


def _mentor_output(domain: str, user_skills: list[str]) -> dict[str, object]:
    domain_info = DOMAIN_MENTOR_DATA.get(domain, {})
    extra_skills = _mentor_skill_gap(domain, user_skills)
    roadmap = domain_info.get("roadmap", {})
    learning_path = domain_info.get("learning_path", {})
    projects = domain_info.get("projects", {})
    resources = _mentor_resources(domain)

    timeline = _mentor_timeline(roadmap)
    mentor_text = _mentor_text(domain, extra_skills, roadmap, resources, learning_path, projects, timeline)
    mentor_json = _mentor_json(domain, extra_skills, roadmap, resources, projects, timeline)
    mentor_report_json = _mentor_report_json(domain, user_skills, extra_skills, roadmap, resources, projects, timeline)

    return {
        "extra_skills": extra_skills,
        "roadmap": roadmap,
        "resources": resources,
        "learning_path": learning_path,
        "projects": projects,
        "timeline": timeline,
        "mentor_text": mentor_text,
        "mentor_json": mentor_json,
        "mentor_report_json": mentor_report_json,
    }


def _ensure_min_list(items: list[str], min_count: int, fallback: list[str]) -> list[str]:
    combined = [item for item in items if item]
    if len(combined) >= min_count:
        return combined[:min_count]
    for item in fallback:
        if item and item not in combined:
            combined.append(item)
        if len(combined) >= min_count:
            break
    return combined


def _mentor_json(
    domain: str,
    extra_skills: dict[str, list[str]],
    roadmap: dict[str, list[str]],
    resources: dict[str, list[dict[str, str]]],
    projects: dict[str, str],
    timeline: dict[str, list[str]],
) -> dict[str, object]:
    cluster_key = _resolve_cluster_from_domain(domain)
    cluster_defaults = CLUSTER_SKILL_LIBRARY.get(cluster_key, CLUSTER_SKILL_LIBRARY["general_technical"])

    def fallback_topics(stage_label: str) -> list[str]:
        stage_focus = {
            "Stage 1 – Foundations": cluster_defaults.get("core", []),
            "Stage 2 – Core Concepts": cluster_defaults.get("core", []) + cluster_defaults.get("supporting", []),
            "Stage 3 – Tools & Frameworks": cluster_defaults.get("tools", cluster_defaults.get("supporting", [])),
            "Stage 4 – Advanced Topics": cluster_defaults.get("advanced", []),
            "Stage 5 – Industry-Level & Deployment": cluster_defaults.get("advanced", []) + cluster_defaults.get("supporting", []),
        }
        base = stage_focus.get(stage_label, cluster_defaults.get("core", []))
        return base[:5] if base else [f"{domain} technical workflow", f"{domain} implementation patterns"]

    def fallback_links(stage_label: str) -> list[str]:
        query = f"{domain} {stage_label} full course"
        return [_resource_link("YouTube", query), _resource_link("YouTube", f"{domain} tutorial full course")]

    stage_map = {
        "Stage 1 \u2013 Foundations": "foundations",
        "Stage 2 \u2013 Core Concepts": "core_concepts",
        "Stage 3 \u2013 Tools & Frameworks": "tools_practical",
        "Stage 4 \u2013 Advanced Topics": "advanced_topics",
        "Stage 5 \u2013 Industry-Level & Deployment": "industry_deployment",
    }
    json_roadmap: dict[str, list[str]] = {}
    json_videos: dict[str, list[str]] = {}
    for stage, key in stage_map.items():
        topics = roadmap.get(stage, [])
        json_roadmap[key] = _ensure_min_list(topics, 5, fallback_topics(stage))
        links = [item.get("link", "") for item in resources.get(stage, []) if item.get("link")]
        json_videos[key] = _ensure_min_list(links, 2, fallback_links(stage))

    recommended_skills = {
        "core_skills": _ensure_min_list(extra_skills.get("core", []), 3, extra_skills.get("core", [])),
        "tools_and_frameworks": _ensure_min_list(extra_skills.get("tools", []), 3, extra_skills.get("tools", [])),
        "supporting_knowledge": _ensure_min_list(extra_skills.get("supporting", []), 3, extra_skills.get("supporting", [])),
        "soft_skills": _ensure_min_list(extra_skills.get("soft", []), 3, extra_skills.get("soft", [])),
        "advanced_skills": _ensure_min_list(extra_skills.get("advanced", []), 3, extra_skills.get("advanced", [])),
    }

    return {
        "recommended_skills": recommended_skills,
        "roadmap": json_roadmap,
        "videos": json_videos,
        "projects": {
            "beginner_project": projects.get("Beginner", f"Build a starter {domain.lower()} project with measurable outcomes."),
            "intermediate_project": projects.get("Intermediate", f"Build an intermediate {domain.lower()} project with APIs and testing."),
            "advanced_project": projects.get("Advanced", f"Build an advanced {domain.lower()} system with architecture documentation."),
            "industry_project": projects.get("Industry-Level", f"Build a production-style {domain.lower()} project with deployment and monitoring."),
        },
        "study_plan": {
            "month1": timeline.get("Month 1", []) or ["Week 1: foundations", "Week 2: foundations", "Week 3: core concepts", "Week 4: review"],
            "month2": timeline.get("Month 2", []) or ["Week 5: tools", "Week 6: tools", "Week 7: intermediate build", "Week 8: review"],
            "month3": timeline.get("Month 3", []) or ["Week 9: advanced topics", "Week 10: advanced topics", "Week 11: deployment", "Week 12: capstone"],
        },
    }


def _mentor_report_json(
    domain: str,
    user_skills: list[str],
    extra_skills: dict[str, list[str]],
    roadmap: dict[str, list[str]],
    resources: dict[str, list[dict[str, str]]],
    projects: dict[str, str],
    timeline: dict[str, list[str]],
) -> dict[str, object]:
    normalized_skills = _normalize_skill_list(user_skills)
    skill_preview = ", ".join(normalized_skills[:3]) if normalized_skills else "your current skills"
    career_summary = (
        f"{domain} aligns well with {skill_preview} and offers strong internship pathways where you can apply "
        "practical problem-solving. Growth potential is solid because demand continues for hands-on, job-ready "
        f"talent across {domain.lower()} teams and projects."
    )

    stage_map = {
        "Stage 1 \u2013 Foundations": "fundamentals",
        "Stage 2 \u2013 Core Concepts": "core_concepts",
        "Stage 3 \u2013 Tools & Frameworks": "tools_practical",
        "Stage 4 \u2013 Advanced Topics": "advanced_topics",
        "Stage 5 \u2013 Industry-Level & Deployment": "industry_deployment",
    }

    cluster_key = _resolve_cluster_from_domain(domain)
    cluster_defaults = CLUSTER_SKILL_LIBRARY.get(cluster_key, CLUSTER_SKILL_LIBRARY["general_technical"])

    def fallback_topics() -> list[str]:
        merged = (
            cluster_defaults.get("core", [])
            + cluster_defaults.get("supporting", [])
            + cluster_defaults.get("advanced", [])
        )
        return merged[:5] if merged else [f"{domain} implementation", f"{domain} quality and testing"]

    def fallback_links(stage_label: str) -> list[str]:
        query = f"{domain} {stage_label} full course"
        return [
            _resource_link("YouTube", query),
            _resource_link("YouTube", f"{domain} tutorial full course"),
        ]

    json_roadmap: dict[str, list[str]] = {}
    json_videos: dict[str, list[str]] = {}
    for stage, key in stage_map.items():
        topics = roadmap.get(stage, [])
        json_roadmap[key] = _ensure_min_list(topics, 5, fallback_topics())
        links = [item.get("link", "") for item in resources.get(stage, []) if item.get("link")]
        json_videos[key] = _ensure_min_list(links, 2, fallback_links(stage))

    skill_gap = {
        "core_skills": _ensure_min_list(extra_skills.get("core", []), 3, extra_skills.get("core", [])),
        "tools_and_frameworks": _ensure_min_list(extra_skills.get("tools", []), 3, extra_skills.get("tools", [])),
        "supporting_knowledge": _ensure_min_list(extra_skills.get("supporting", []), 3, extra_skills.get("supporting", [])),
        "soft_skills": _ensure_min_list(extra_skills.get("soft", []), 3, extra_skills.get("soft", [])),
        "advanced_skills": _ensure_min_list(extra_skills.get("advanced", []), 3, extra_skills.get("advanced", [])),
    }

    internship_preparation = {
        "resume_tips": [
            f"Highlight {domain.lower()} projects with measurable outcomes and clear responsibilities.",
            "List tools and frameworks in a dedicated skills section with proficiency levels.",
            "Use concise bullet points focused on impact, not just tasks.",
        ],
        "interview_topics": [
            f"{domain} fundamentals and core concepts",
            "problem-solving walkthroughs and reasoning",
            "project deep-dives with tradeoffs and decisions",
        ],
        "portfolio_suggestions": [
            f"Include 2–3 {domain.lower()} projects that show increasing complexity.",
            "Add a README with setup steps, screenshots, and key learnings.",
            "Show version control history to demonstrate collaboration habits.",
        ],
    }

    study_plan = {
        "month1": timeline.get("Month 1", []) or ["Week 1: foundations", "Week 2: foundations", "Week 3: core concepts", "Week 4: review"],
        "month2": timeline.get("Month 2", []) or ["Week 5: tools", "Week 6: tools", "Week 7: intermediate build", "Week 8: review"],
        "month3": timeline.get("Month 3", []) or ["Week 9: advanced topics", "Week 10: advanced topics", "Week 11: deployment", "Week 12: capstone"],
    }

    return {
        "career_summary": career_summary,
        "skill_gap": skill_gap,
        "roadmap": json_roadmap,
        "videos": json_videos,
        "projects": {
            "beginner_project": projects.get("Beginner", f"Starter {domain.lower()} project with clear scope and delivery."),
            "intermediate_project": projects.get("Intermediate", f"Intermediate {domain.lower()} workflow with integration and testing."),
            "advanced_project": projects.get("Advanced", f"Advanced {domain.lower()} system with technical documentation."),
            "industry_project": projects.get("Industry-Level", f"Production-style {domain.lower()} capstone with deployment pipeline."),
        },
        "internship_preparation": internship_preparation,
        "study_plan": study_plan,
    }


def _mentor_text(
    domain: str,
    extra_skills: dict[str, list[str]],
    roadmap: dict[str, list[str]],
    resources: dict[str, list[dict[str, str]]],
    learning_path: dict[str, list[str]],
    projects: dict[str, str],
    timeline: dict[str, list[str]],
) -> str:
    lines: list[str] = []
    lines.append("Suggested Skills for Career Growth:")
    lines.append("")
    lines.append("Core Technical Skills:")
    for item in extra_skills.get("core", []) or ["Keep strengthening core skills."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Tools & Frameworks:")
    for item in extra_skills.get("tools", []) or ["Keep strengthening tooling."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Supporting Knowledge:")
    for item in extra_skills.get("supporting", []) or ["Keep strengthening supporting knowledge."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Soft Skills:")
    for item in extra_skills.get("soft", []) or ["Keep strengthening soft skills."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Advanced Skills:")
    for item in extra_skills.get("advanced", []) or ["Keep strengthening advanced skills."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Complete Learning Roadmap:")
    for stage, topics in roadmap.items():
        lines.append("")
        lines.append(f"{stage}:")
        for topic in topics:
            lines.append(f"- {topic}")
        lines.append("")
        lines.append("Recommended Videos:")
        for item in resources.get(stage, []):
            title = item.get("title", "Resource")
            platform = item.get("platform", "YouTube")
            link = item.get("link", "")
            if link:
                lines.append(f"- {title} \u2013 {link}")
            else:
                lines.append(f"- {title} \u2013 {platform}")
    lines.append("")
    lines.append("Projects:")
    if projects:
        lines.append("Beginner:")
        lines.append(f"- {projects.get('Beginner', f'Build a starter {domain.lower()} project with measurable scope.')}")
        lines.append("")
        lines.append("Intermediate:")
        lines.append(f"- {projects.get('Intermediate', f'Build an intermediate {domain.lower()} integration project.')}")
        lines.append("")
        lines.append("Advanced:")
        lines.append(f"- {projects.get('Advanced', f'Build an advanced {domain.lower()} architecture project.')}")
        lines.append("")
        lines.append("Industry-Level:")
        lines.append(f"- {projects.get('Industry-Level', f'Build a production-style {domain.lower()} capstone with deployment.')}")
    lines.append("")
    lines.append("3-Month Study Plan:")
    for month, weeks in timeline.items():
        lines.append("")
        lines.append(f"{month}:")
        for week in weeks:
            lines.append(f"- {week}")
    return "\n".join(lines).strip()


def _mentor_timeline(roadmap: dict[str, list[str]]) -> dict[str, list[str]]:
    stages_order = [
        "Stage 1 \u2013 Foundations",
        "Stage 2 \u2013 Core Concepts",
        "Stage 3 \u2013 Tools & Frameworks",
        "Stage 4 \u2013 Advanced Topics",
        "Stage 5 \u2013 Industry-Level & Deployment",
    ]
    ordered_topics: list[str] = []
    for stage in stages_order:
        ordered_topics.extend(roadmap.get(stage, []))

    if not ordered_topics:
        return {
            "Month 1": [
                "Week 1: fundamentals overview",
                "Week 2: practice basics",
                "Week 3: core concepts",
                "Week 4: review",
            ],
            "Month 2": [
                "Week 5: tools and practice",
                "Week 6: tools and practice",
                "Week 7: intermediate build",
                "Week 8: review",
            ],
            "Month 3": [
                "Week 9: advanced topics",
                "Week 10: advanced topics",
                "Week 11: deployment",
                "Week 12: capstone",
            ],
        }

    weeks = 12
    chunk_size = max(1, len(ordered_topics) // weeks)
    buckets: list[list[str]] = []
    current: list[str] = []
    for topic in ordered_topics:
        current.append(topic)
        if len(current) >= chunk_size:
            buckets.append(current)
            current = []
    if current:
        buckets.append(current)

    while len(buckets) < weeks:
        buckets.append(["review and practice"])
    if len(buckets) > weeks:
        overflow = []
        for extra in buckets[weeks:]:
            overflow.extend(extra)
        buckets = buckets[:weeks]
        buckets[-1].extend(overflow)

    def week_line(index: int, topics: list[str]) -> str:
        focus = ", ".join(topics[:3])
        return f"Week {index}: {focus}"

    week_lines = [week_line(i + 1, buckets[i]) for i in range(weeks)]
    return {
        "Month 1": week_lines[0:4],
        "Month 2": week_lines[4:8],
        "Month 3": week_lines[8:12],
    }


def _build_insights_from_manual(education: str, skills: str) -> ResumeInsights:
    skill_list = _standardize_skills(skills)
    return ResumeInsights(
        education=education,
        skills=skill_list,
        projects=[],
        tools=[],
        certifications=[],
        sections_found=["education", "skills"],
        has_structure=True,
    )


def _validate_inputs(education: str, skills: str) -> list[str]:
    errors = []
    if len(education.strip()) < 2:
        errors.append("Education level is required.")
    if len(skills.strip()) < 2:
        errors.append("Key technical skills are required.")
    return errors


def _qualitative_match(score: float) -> str:
    if score >= 0.7:
        return "Strong Alignment"
    if score >= 0.5:
        return "High Relevance"
    return "Emerging Opportunity"


def _extract_profile_from_request(req) -> tuple[ResumeInsights, str]:
    if req.is_json:
        data = req.get_json(force=True)
        education = _clean_text(data.get("education"))
        skills = _clean_text(data.get("skills"))
        errors = _validate_inputs(education, skills)
        if errors:
            raise ResumeProcessingError(" ".join(errors))
        return _build_insights_from_manual(education, skills), "manual"

    mode = _clean_text(req.form.get("input_mode")) or "manual"
    if mode == "manual":
        education = _clean_text(req.form.get("education"))
        skills = _clean_text(req.form.get("skills"))
        errors = _validate_inputs(education, skills)
        if errors:
            raise ResumeProcessingError(" ".join(errors))
        return _build_insights_from_manual(education, skills), "manual"

    if mode == "resume_file":
        resume_file = req.files.get("resume_file")
        if not resume_file or not resume_file.filename:
            raise ResumeProcessingError("Resume file is required.")
        text = extract_text_from_upload(resume_file)
        insights = parse_resume_text(text, skill_keywords=SKILL_KEYWORDS)
        if not insights.skills:
            raise ResumeProcessingError("Resume parsing did not detect technical skills.")
        return insights, "resume_file"

    if mode == "resume_image":
        resume_image = req.files.get("resume_image")
        if not resume_image or not resume_image.filename:
            raise ResumeProcessingError("Resume image is required.")
        text = extract_text_from_image_upload(resume_image)
        insights = parse_resume_text(text, skill_keywords=SKILL_KEYWORDS)
        if not insights.skills:
            raise ResumeProcessingError("Resume OCR did not detect technical skills.")
        return insights, "resume_image"

    raise ResumeProcessingError("Unsupported input mode.")


def _clean_resume_text(text: str) -> str:
    cleaned = (text or "").replace("\x00", " ").replace("\u00a0", " ")
    cleaned = re.sub(r"[\r\t]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    cleaned = re.sub(r"[ ]{2,}", " ", cleaned)
    return cleaned.strip()


def _extract_resume_text_for_pipeline(req) -> tuple[str, str, list[str]]:
    if req.is_json:
        data = req.get_json(force=True)
        mode = _clean_text(data.get("input_mode")) or "manual_text"
        manual_skills = _normalize_skill_list(
            _standardize_skills(
                _clean_text(data.get("manual_skills"))
                or _clean_text(data.get("skills"))
            )
        )
        if mode in {"manual_text", "manual"}:
            text = _clean_resume_text(data.get("resume_text", "") or data.get("manual_text", "") or data.get("text", ""))
            if not text:
                text = _clean_resume_text(f"{data.get('education', '')} {data.get('skills', '')}")
            if not text:
                raise ResumeProcessingError("Manual text input is required.")
            return text, "manual_text", manual_skills
        raise ResumeProcessingError("For JSON, use input_mode='manual_text' with resume_text.")

    mode = _clean_text(req.form.get("input_mode")) or "manual_text"
    manual_skills = _normalize_skill_list(
        _standardize_skills(_clean_text(req.form.get("manual_skills")) or _clean_text(req.form.get("skills")))
    )
    if mode in {"manual_text", "manual"}:
        text = _clean_resume_text(req.form.get("resume_text", "") or req.form.get("manual_text", ""))
        if not text:
            text = _clean_resume_text(f"{req.form.get('education', '')} {req.form.get('skills', '')}")
        if not text:
            raise ResumeProcessingError("Manual text input is required.")
        return text, "manual_text", manual_skills

    if mode == "resume_image":
        resume_image = req.files.get("resume_image") or req.files.get("image") or req.files.get("file")
        if not resume_image or not resume_image.filename:
            raise ResumeProcessingError("Resume image is required.")
        filename = (resume_image.filename or "").lower()
        if not filename.endswith((".png", ".jpg", ".jpeg")):
            raise ResumeProcessingError("Image must be PNG, JPG, or JPEG.")
        return _clean_resume_text(extract_text_from_image_upload(resume_image)), "resume_image", manual_skills

    if mode in {"resume_pdf", "resume_file"}:
        resume_file = req.files.get("resume_pdf") or req.files.get("resume_file") or req.files.get("file")
        if not resume_file or not resume_file.filename:
            raise ResumeProcessingError("Resume PDF is required.")
        filename = (resume_file.filename or "").lower()
        if not filename.endswith(".pdf"):
            raise ResumeProcessingError("Only PDF is supported for resume_pdf mode.")
        return _clean_resume_text(extract_text_from_upload(resume_file)), "resume_pdf", manual_skills

    raise ResumeProcessingError("Unsupported input_mode. Use manual_text, resume_image, or resume_pdf.")


def _extract_skills_from_resume_text(text: str) -> list[str]:
    lowered = (text or "").lower()
    normalized = re.sub(r"[^a-z0-9+.#/\s-]", " ", lowered)
    found: list[str] = []
    for keyword in PIPELINE_SKILL_DICTIONARY:
        if not keyword:
            continue
        if re.fullmatch(r"[a-z0-9]+", keyword):
            if re.search(r"\b" + re.escape(keyword) + r"\b", normalized):
                found.append(keyword)
        elif keyword in normalized:
            found.append(keyword)

    standardized = _normalize_skill_list(_standardize_skills(", ".join(found)))
    if standardized:
        return standardized

    tokens = re.findall(r"[a-z][a-z0-9+.#-]{2,}", normalized)
    token_counts = Counter(token for token in tokens if token not in PIPELINE_TOKEN_STOPWORDS)
    fallback = [token for token, _ in token_counts.most_common(8)]
    if fallback:
        return fallback

    if tokens:
        return list(dict.fromkeys(tokens[:5]))
    return ["problem solving", "communication", "team collaboration"]


def _predict_domain_and_confidence(skills: list[str], resume_text: str) -> tuple[str, float]:
    prediction_blob = " ".join(skills).strip()
    if not prediction_blob:
        prediction_blob = _clean_resume_text(resume_text)
    model_input = f"general education {prediction_blob}"
    domain = _model.predict([model_input])[0]

    confidence = 0.0
    clf = _model.named_steps.get("clf")
    if hasattr(clf, "predict_proba"):
        probabilities = _model.predict_proba([model_input])[0]
        classes = list(clf.classes_)
        if domain in classes:
            confidence = float(probabilities[classes.index(domain)])
        else:
            confidence = float(max(probabilities))
    return str(domain), max(0.0, min(1.0, confidence))


def _resume_skill_gap(domain: str, extracted_skills: list[str]) -> tuple[int, list[str], list[str], list[str]]:
    required = _domain_skill_map.get(domain, [])[:15]
    if not required:
        cluster = _resolve_cluster_from_domain(domain)
        strict_defaults = STRICT_DOMAIN_SKILL_MAPPING.get(cluster, STRICT_DOMAIN_SKILL_MAPPING["general_technical"])
        required = strict_defaults.get("core", []) + strict_defaults.get("tools", [])

    matched = [skill for skill in required if any(_skill_matches(user_skill, skill) for user_skill in extracted_skills)]
    missing = [skill for skill in required if skill not in matched]
    if required:
        match_pct = int(round((len(matched) / len(required)) * 100))
    else:
        match_pct = 0

    cluster = _resolve_cluster_from_domain(domain)
    suggested = _expand_skill_pathway(_domain_skill_map, domain, cluster, extracted_skills)
    recommended_pool = missing + suggested.get("core", []) + suggested.get("tools", []) + suggested.get("advanced", [])
    recommended: list[str] = []
    for skill in recommended_pool:
        if skill and skill not in recommended and not any(_skill_matches(skill, s) for s in extracted_skills):
            recommended.append(skill)
    return match_pct, matched, missing, recommended[:10]


def _predict_top_domains_from_input(skills: list[str], resume_text: str, top_n: int = 3) -> list[dict[str, float | str]]:
    prediction_blob = " ".join(skills).strip()
    if not prediction_blob:
        prediction_blob = _clean_resume_text(resume_text)
    pairs = predict_top_domains(_model, "general education", prediction_blob, top_n=top_n)
    if not pairs:
        domain, confidence = _predict_domain_and_confidence(skills, resume_text)
        return [{"domain": domain, "confidence": confidence}]
    return [{"domain": str(domain), "confidence": float(score)} for domain, score in pairs]


def _unique_preserve(values: list[str]) -> list[str]:
    unique: list[str] = []
    for value in values:
        item = (value or "").strip().lower()
        if item and item not in unique:
            unique.append(item)
    return unique


def _ensure_minimum_list(items: list[str], minimum: int, fallback: list[str]) -> list[str]:
    merged = _unique_preserve(items)
    for item in fallback:
        cleaned = (item or "").strip().lower()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
        if len(merged) >= minimum:
            break
    return merged[:max(minimum, len(merged))]


def _required_skill_set_for_domain(domain: str) -> dict[str, list[str]]:
    cluster = _resolve_cluster_from_domain(domain)
    strict = STRICT_DOMAIN_SKILL_MAPPING.get(cluster, STRICT_DOMAIN_SKILL_MAPPING["general_technical"])
    library = CLUSTER_SKILL_LIBRARY.get(cluster, CLUSTER_SKILL_LIBRARY["general_technical"])
    learned = _domain_skill_map.get(domain, [])[:14]

    core = _ensure_minimum_list(strict.get("core", []) + library.get("core", []) + learned[:6], 4, PIPELINE_EXTRA_SKILLS)
    tools = _ensure_minimum_list(
        strict.get("tools", []) + library.get("supporting", []) + learned[6:10],
        4,
        ["git", "docker", "github", "postman", "power bi", "tableau"],
    )
    supporting = _ensure_minimum_list(
        library.get("supporting", []) + ["problem solving", "communication", "version control"],
        2,
        ["project documentation", "testing basics"],
    )
    advanced = _ensure_minimum_list(
        strict.get("advanced", []) + library.get("advanced", []) + learned[10:14],
        2,
        ["system design basics", "performance optimization"],
    )
    return {
        "core_skills": core[:4],
        "tools_frameworks": tools[:4],
        "supporting_knowledge": supporting[:2],
        "advanced_skills": advanced[:2],
    }


def _domain_skill_match_breakdown(
    domain: str, extracted_skills: list[str]
) -> tuple[int, list[str], list[str], dict[str, list[str]], list[str]]:
    required_map = _required_skill_set_for_domain(domain)
    required_total = (
        required_map["core_skills"]
        + required_map["tools_frameworks"]
        + required_map["supporting_knowledge"]
        + required_map["advanced_skills"]
    )
    matched: list[str] = []
    for req_skill in required_total:
        if any(_skill_matches(user_skill, req_skill) for user_skill in extracted_skills):
            matched.append(req_skill)
    missing = [skill for skill in required_total if skill not in matched]
    match_pct = int(round((len(matched) / max(1, len(required_total))) * 100))

    recommended = {
        "core_skills": [skill for skill in required_map["core_skills"] if skill in missing][:4],
        "tools_frameworks": [skill for skill in required_map["tools_frameworks"] if skill in missing][:4],
        "supporting_knowledge": [skill for skill in required_map["supporting_knowledge"] if skill in missing][:2],
        "advanced_skills": [skill for skill in required_map["advanced_skills"] if skill in missing][:2],
    }

    for key in ("core_skills", "tools_frameworks", "supporting_knowledge", "advanced_skills"):
        minimum = 4 if key in {"core_skills", "tools_frameworks"} else 2
        recommended[key] = _ensure_minimum_list(recommended[key], minimum, required_map[key])[:minimum]

    flattened_recommended = (
        recommended["core_skills"]
        + recommended["tools_frameworks"]
        + recommended["supporting_knowledge"]
        + recommended["advanced_skills"]
    )
    return match_pct, _unique_preserve(matched), _unique_preserve(missing), recommended, _unique_preserve(flattened_recommended)


def _learning_difficulty(match_pct: int) -> str:
    if match_pct >= 75:
        return "Beginner Friendly"
    if match_pct >= 50:
        return "Moderate"
    return "Challenging"


def _salary_estimate_for_domain(domain: str) -> str:
    cluster = _resolve_cluster_from_domain(domain)
    ranges = {
        "data_science": "$18,000-$42,000 per year",
        "software_development": "$20,000-$45,000 per year",
        "ux_research_design": "$16,000-$35,000 per year",
        "general_technical": "$15,000-$35,000 per year",
    }
    return ranges.get(cluster, ranges["general_technical"])


def _career_growth_path_5y(domain: str) -> list[str]:
    cluster = _resolve_cluster_from_domain(domain)
    templates = {
        "data_science": [
            f"Year 1: {domain} Intern",
            "Year 2: Junior Data Analyst / ML Associate",
            "Year 3: Data Scientist / ML Engineer",
            "Year 4: Senior Data Scientist",
            "Year 5: AI Product Lead / Analytics Lead",
        ],
        "software_development": [
            f"Year 1: {domain} Intern",
            "Year 2: Junior Software Engineer",
            "Year 3: Software Engineer II / Full Stack Developer",
            "Year 4: Senior Software Engineer",
            "Year 5: Tech Lead / Engineering Manager Track",
        ],
        "ux_research_design": [
            f"Year 1: {domain} Intern",
            "Year 2: Junior UX Designer / Research Assistant",
            "Year 3: UX Designer / Product Designer",
            "Year 4: Senior UX Designer",
            "Year 5: UX Lead / Product Design Strategist",
        ],
        "general_technical": [
            f"Year 1: {domain} Intern",
            "Year 2: Junior Associate Role",
            "Year 3: Mid-Level Specialist",
            "Year 4: Senior Specialist",
            "Year 5: Team Lead / Domain Specialist",
        ],
    }
    return templates.get(cluster, templates["general_technical"])


def _skill_roi_ranking(missing_skills: list[str]) -> list[dict[str, str]]:
    roi_weights = {
        "python": 9.5,
        "sql": 9.4,
        "java": 8.9,
        "javascript": 8.8,
        "machine learning": 9.3,
        "data structures": 8.7,
        "docker": 8.6,
        "aws": 8.8,
        "power bi": 8.5,
        "tableau": 8.3,
        "git": 8.4,
        "api security": 8.2,
    }
    ranked: list[dict[str, str]] = []
    for skill in missing_skills:
        score = 7.5
        for key, weight in roi_weights.items():
            if _skill_matches(skill, key):
                score = weight
                break
        ranked.append(
            {
                "skill": skill,
                "roi_score": f"{score:.1f}/10",
                "reason": "High recruiter demand and cross-domain transferability.",
            }
        )
    ranked.sort(key=lambda item: float(item["roi_score"].split("/")[0]), reverse=True)
    if not ranked:
        ranked = [
            {"skill": "python", "roi_score": "9.5/10", "reason": "High recruiter demand and cross-domain transferability."},
            {"skill": "sql", "roi_score": "9.4/10", "reason": "Core requirement across analytics and engineering roles."},
            {"skill": "git", "roi_score": "8.4/10", "reason": "Essential for collaborative delivery in internships."},
        ]
    return ranked[:8]


def _internship_readiness_score(match_pct: int, confidence: float, extracted_skills: list[str]) -> int:
    skill_depth = min(25, len(extracted_skills) * 2)
    score = int(round((match_pct * 0.55) + (confidence * 100 * 0.30) + skill_depth))
    return max(35, min(98, score))


def _internship_links_for_roles(roles: list[str]) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    for role in roles:
        query = f"{role} internship"
        links.append(
            {
                "platform": "LinkedIn",
                "role": role,
                "url": f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(query)}",
            }
        )
        links.append(
            {
                "platform": "Internshala",
                "role": role,
                "url": f"https://internshala.com/internships/keywords-{quote_plus(query).replace('+', '-')}",
            }
        )
    return links


def _internship_suggestions(
    top_domains: list[dict[str, float | str]],
    extracted_skills: list[str],
    matched_skills: list[str],
    missing_skills: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    suggestions: list[dict[str, object]] = []
    role_titles: list[str] = []
    for domain_item in top_domains[:3]:
        domain = str(domain_item.get("domain", "")).strip() or "Software Development"
        role_title = f"{domain} Intern"
        role_titles.append(role_title)
        required = _required_skill_set_for_domain(domain)
        required_skills = (
            required["core_skills"][:3]
            + required["tools_frameworks"][:2]
            + required["supporting_knowledge"][:1]
        )
        qualifying = matched_skills[:4] if matched_skills else extracted_skills[:4]
        improvements = missing_skills[:4] if missing_skills else required["advanced_skills"][:2]
        suggestions.append(
            {
                "role_title": role_title,
                "required_skills": required_skills,
                "why_user_qualifies": (
                    f"Profile already aligns through skills like {', '.join(qualifying) if qualifying else 'technical fundamentals'}."
                ),
                "improve_before_applying": improvements,
            }
        )
    if not suggestions:
        suggestions = [
            {
                "role_title": "Software Development Intern",
                "required_skills": ["python", "git", "data structures", "sql", "apis"],
                "why_user_qualifies": "Foundational technical skills detected from resume analysis.",
                "improve_before_applying": ["system design basics", "testing", "project documentation"],
            }
        ]
        role_titles = ["Software Development Intern"]
    return suggestions, _internship_links_for_roles(role_titles)


def _has_dictionary_skill_match(skills: list[str]) -> bool:
    for skill in skills:
        if any(_skill_matches(skill, keyword) for keyword in PIPELINE_SKILL_DICTIONARY):
            return True
    return False


def _is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"https", "http"} and bool(parsed.netloc)
    except ValueError:
        return False


def _experience_tier(education_level: str, skills: list[str]) -> str:
    score = len(skills)
    if education_level in {"Postgraduate", "Doctorate"}:
        score += 2
    if education_level == "Diploma":
        score += 1
    if score >= 8:
        return "Advanced"
    if score >= 4:
        return "Intermediate"
    return "Beginner"


def _maturity_label(education_level: str, skills: list[str]) -> str:
    score = len(skills)
    if education_level in {"Postgraduate", "Doctorate"}:
        score += 2
    if education_level == "Diploma":
        score += 1
    if score >= 8:
        return "Advanced"
    if score >= 4:
        return "Practitioner"
    return "Early Learner"


def _detect_specialization(skills: list[str]) -> str:
    blob = " ".join(skills)
    for specialization, keywords in SPECIALIZATION_SIGNALS.items():
        if any(k in blob for k in keywords):
            return specialization
    return "Generalist"

def _orientation(skills: list[str]) -> str:
    blob = " ".join(skills)
    for orientation, keywords in ORIENTATION_SIGNALS.items():
        if any(k in blob for k in keywords):
            return orientation
    return "General"


def _skill_density(skills: list[str]) -> str:
    unique_count = len(set(skills))
    if unique_count >= 8:
        return "High"
    if unique_count >= 4:
        return "Medium"
    return "Low"


def _specialization_depth(skills: list[str], specialization: str) -> str:
    if specialization == "Generalist":
        return "Broad"
    keywords = SPECIALIZATION_SIGNALS.get(specialization, [])
    hits = sum(1 for k in keywords if k in " ".join(skills))
    if hits >= 4:
        return "Deep"
    if hits >= 2:
        return "Focused"
    return "Broad"


def _profile_intelligence(education: str, skills: list[str]) -> ProfileVector:
    education_level = map_education_level(education)
    tier = _experience_tier(education_level, skills)
    maturity = _maturity_label(education_level, skills)
    specialization = _detect_specialization(skills)
    orientation = _orientation(skills)
    density = _skill_density(skills)
    depth = _specialization_depth(skills, specialization)
    intent = f"{maturity} profile with {orientation.lower()} orientation and {specialization.lower()} focus."
    return ProfileVector(
        education_level=education_level,
        maturity=maturity,
        orientation=orientation,
        experience_tier=tier,
        skill_density=density,
        specialization=specialization,
        specialization_depth=depth,
        intent_summary=intent,
    )


def _education_relevance(domain: str, education_level: str) -> float:
    relevant_levels = DOMAIN_EDU_RELEVANCE.get(domain, set())
    return 0.9 if education_level in relevant_levels else 0.55


def _readiness_score(
    skill_match_percent: int,
    education_alignment: float,
    has_projects: bool,
) -> dict[str, object]:
    skill_component = (max(0, min(skill_match_percent, 100)) / 100.0) * 50
    edu_component = max(0.0, min(education_alignment, 1.0)) * 20
    project_component = 30 if has_projects else 0
    score = int(round(skill_component + edu_component + project_component))
    summary = f"Internship readiness score: {score}/100 based on skills, education, and projects."
    return {"readiness_score": score, "evaluation_summary": summary}


def _skill_relevance(domain_skill_map: dict[str, list[str]], domain: str, skills: list[str]) -> float:
    domain_skills = domain_skill_map.get(domain, [])
    if not domain_skills:
        return 0.4
    required_match = 0
    for required_skill in domain_skills:
        if any(_skill_matches(user_skill, required_skill) for user_skill in skills):
            required_match += 1
    user_overlap = _user_skill_overlap_ratio(domain_skill_map, domain, skills)
    required_coverage = required_match / max(1, len(domain_skills))
    return min(1.0, (0.6 * required_coverage) + (0.4 * user_overlap))


def _rank_domains(
    model,
    domain_skill_map: dict[str, list[str]],
    education_level: str,
    skills: list[str],
    education_text: str,
    top_n: int = 4,
) -> list[dict[str, float]]:
    dominant_cluster, dominant_confidence, _cluster_scores = _cluster_match_info(skills)
    candidate_count = max(top_n, len(domain_skill_map))
    candidates = predict_top_domains(model, education_text, " ".join(skills), top_n=candidate_count)
    ranked: list[dict[str, float]] = []
    for domain, model_score in candidates:
        skill_score = _skill_relevance(domain_skill_map, domain, skills)
        edu_score = _education_relevance(domain, education_level)
        market_score = MARKET_DEMAND.get(domain, 0.6)
        growth_score = GROWTH_POTENTIAL.get(domain, 0.6)
        cluster_score = _domain_cluster_relevance(domain, dominant_cluster)
        user_overlap_ratio = _user_skill_overlap_ratio(domain_skill_map, domain, skills)
        cluster_boost = 0.0
        cluster_override = False
        if dominant_confidence >= CLUSTER_OVERRIDE_THRESHOLD:
            if cluster_score > 0:
                cluster_boost = 0.22 * dominant_confidence
                cluster_boost += 0.10 * _preferred_domain_boost(domain, dominant_cluster)
                cluster_override = True
            else:
                cluster_boost = -0.15 * dominant_confidence
        final_score = (
            (0.32 * skill_score)
            + (0.18 * edu_score)
            + (MARKET_DEMAND_WEIGHT * market_score)
            + (0.10 * growth_score)
            + (0.18 * float(model_score))
            + cluster_boost
        )
        ranked.append(
            {
                "domain": domain,
                "final_score": final_score,
                "model_score": model_score,
                "skill_score": skill_score,
                "edu_score": edu_score,
                "market_score": market_score,
                "growth_score": growth_score,
                "cluster_score": cluster_score,
                "cluster_override": cluster_override,
                "dominant_cluster": dominant_cluster,
                "dominant_cluster_confidence": dominant_confidence,
                "user_overlap_ratio": user_overlap_ratio,
            }
        )
    ranked.sort(key=lambda x: x["final_score"], reverse=True)

    strong_single_skill = len(skills) == 1 and dominant_confidence >= CLUSTER_OVERRIDE_THRESHOLD
    if strong_single_skill:
        filtered = _filter_domains_by_cluster(ranked, dominant_cluster)
        if filtered:
            ranked = filtered
        else:
            fallback_domain = _choose_cluster_fallback_domain(ranked, dominant_cluster, domain_skill_map)
            ranked = [row for row in ranked if row["domain"] == fallback_domain] or ranked[:1]
        if ranked:
            ranked[0]["single_skill_override"] = True

    if ranked and ranked[0]["user_overlap_ratio"] < DOMAIN_OVERLAP_MIN:
        ranked = sorted(
            ranked,
            key=lambda x: (x["user_overlap_ratio"], x["skill_score"], x["final_score"]),
            reverse=True,
        )
        if dominant_cluster:
            clustered = _filter_domains_by_cluster(ranked, dominant_cluster)
            if clustered:
                ranked = clustered
        technical_ranked = [item for item in ranked if _is_technical_domain(item["domain"])]
        if technical_ranked:
            ranked = technical_ranked
        if ranked:
            ranked[0]["consistency_adjusted"] = True
    return ranked


def _build_opportunities(domain: str, tier: str, specialization: str, skills: list[str]) -> list[dict[str, str]]:
    now = time.time()
    cache_key = f"{domain.lower()}::{tier.lower()}::{specialization.lower()}"
    cached = OPPORTUNITY_CACHE.get(cache_key)
    if cached and now - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    domain_tokens = [domain]
    cluster_key, _confidence, _scores = _cluster_match_info(skills)
    cluster = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {})
    for label in cluster.get("priority_domains", []):
        if label not in domain_tokens:
            domain_tokens.append(label)
    query_terms = [
        f"{domain_tokens[0]} intern",
        f"{domain_tokens[0]} internship",
        f"{domain_tokens[min(1, len(domain_tokens)-1)]} internship",
    ]

    results: list[dict[str, str]] = []
    for idx, query_text in enumerate(query_terms):
        query = quote_plus(query_text)
        for source in PLATFORM_SOURCES:
            url = source["base_url"].format(query=query)
            if not _is_valid_url(url):
                continue
            results.append(
                {
                    "title": f"{query_text.title()} - {source['name']}",
                    "platform": source["name"],
                    "url": url,
                    "reason": _opportunity_reason(domain, specialization, skills),
                    "score": _opportunity_score(domain, tier, skills) - (0.03 * idx),
                }
            )

    unique: dict[str, dict[str, str]] = {}
    for item in results:
        if item["url"] not in unique:
            unique[item["url"]] = item

    final = list(unique.values())
    final.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    if len(final) < 2:
        fallback_titles = [
            f"{domain} Intern",
            f"{domain} Internship",
            f"{domain_tokens[min(1, len(domain_tokens)-1)]} Internship",
        ]
        fallback = [
            {
                "title": f"{fallback_titles[0]} - LinkedIn",
                "platform": "LinkedIn",
                "url": f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(fallback_titles[0])}",
                "reason": _opportunity_reason(domain, specialization, skills),
                "score": 0.75,
            },
            {
                "title": f"{fallback_titles[1]} - Internshala",
                "platform": "Internshala",
                "url": f"https://internshala.com/internships/keywords-{quote_plus(fallback_titles[1])}",
                "reason": _opportunity_reason(domain, specialization, skills),
                "score": 0.73,
            },
            {
                "title": f"{fallback_titles[2]} - LinkedIn",
                "platform": "LinkedIn",
                "url": f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(fallback_titles[2])}",
                "reason": _opportunity_reason(domain, specialization, skills),
                "score": 0.72,
            },
        ]
        for item in fallback:
            if item["url"] not in unique:
                unique[item["url"]] = item
        final = list(unique.values())
        final.sort(key=lambda x: x.get("score", 0.0), reverse=True)

    final = final[:3]
    OPPORTUNITY_CACHE[cache_key] = (now, final)
    return final


def _build_explanations(
    domain: str,
    skills: list[str],
    education_level: str,
    ranking: list[dict[str, float]],
) -> list[str]:
    skill_overlap = len(skills)
    education_note = "Education alignment supports the foundational requirements of this domain."
    if education_level in {"Postgraduate", "Doctorate"}:
        education_note = "Advanced education alignment supports higher-complexity work in this domain."
    elif education_level == "Diploma":
        education_note = "Practical education alignment supports hands-on responsibilities in this domain."

    skill_note = "Current skills align with the core requirements of this domain."
    if skill_overlap >= 6:
        skill_note = "Skill coverage indicates readiness for core responsibilities in this domain."
    elif skill_overlap <= 2:
        skill_note = "Existing skills align with entry-level requirements in this domain."

    trend = _trend_insight(domain)
    growth_note = f"Career growth alignment is supported by a {trend['status'].lower()} market outlook."

    comparison_note = "Alternative domains scored lower on skill alignment or growth potential."
    if ranking and len(ranking) > 1:
        alternative = ranking[1]["domain"]
        comparison_note = (
            f"{alternative} ranked lower due to weaker skill alignment or lower growth potential."
        )
    consistency_note = "Domain recommendation is consistent with your current skills."
    if ranking and ranking[0].get("cluster_override"):
        cluster_key = ranking[0].get("dominant_cluster", "")
        cluster_label = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {}).get("label", "your dominant skill cluster")
        consistency_note = (
            f"Rule-based override applied: your skills strongly match the {cluster_label} cluster."
        )
    if ranking and ranking[0].get("consistency_adjusted"):
        consistency_note = (
            "Domain ranking was recalculated to enforce minimum skill-domain overlap and avoid unrelated recommendations."
        )
    return [skill_note, education_note, growth_note, comparison_note, consistency_note]


def _trend_insight(domain: str) -> dict[str, str]:
    status, summary = TREND_INSIGHTS.get(
        domain,
        ("Stable", "Market activity is steady with consistent entry-level opportunities."),
    )
    return {"status": status, "summary": summary}


def _wrap_lines(text: str, width: int = 92) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    count = 0
    for word in words:
        if count + len(word) + (1 if current else 0) > width:
            lines.append(" ".join(current))
            current = [word]
            count = len(word)
        else:
            current.append(word)
            count += len(word) + (1 if current else 0)
    if current:
        lines.append(" ".join(current))
    return lines


def _build_report_payload(analysis: dict) -> dict:
    insights = analysis["resume_insights"]
    profile = analysis["profile"]
    return {
        "candidate_summary": {
            "education": insights.get("education", ""),
            "skills": insights.get("skills", []),
            "orientation": profile.get("orientation", ""),
            "specialization": profile.get("specialization", ""),
            "maturity": profile.get("maturity", ""),
        },
        "cv_score": analysis.get("cv_score", 0),
        "cv_breakdown": analysis.get("cv_breakdown", {}),
        "recommended_domain": analysis.get("domain", ""),
        "secondary_domain": analysis.get("secondary_domain", ""),
        "trend": analysis.get("trend", {}),
        "reasoning": analysis.get("why", []),
        "skill_gap": analysis.get("skill_gap", {}),
        "roadmap": analysis.get("roadmap", {}),
        "improvements": analysis.get("improvements", {}),
        "opportunities": analysis.get("opportunities", []),
        "disclaimer": analysis.get("disclaimer", ""),
    }


def _generate_pdf_report(payload: dict) -> bytes:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.pdfgen import canvas
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("PDF report generation requires reportlab.") from exc

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    x = 50
    y = height - 60

    def draw_heading(text: str):
        nonlocal y
        c.setFont("Helvetica-Bold", 14)
        c.setFillColor(colors.HexColor("#0b2c4d"))
        c.drawString(x, y, text)
        y -= 18

    def draw_text(text: str, size: int = 10, color="#1f2937"):
        nonlocal y
        c.setFont("Helvetica", size)
        c.setFillColor(colors.HexColor(color))
        for line in _wrap_lines(text):
            c.drawString(x, y, line)
            y -= 14

    def draw_list(items: list[str]):
        nonlocal y
        for item in items:
            for line in _wrap_lines(f"- {item}"):
                c.drawString(x, y, line)
                y -= 14

    c.setFont("Helvetica-Bold", 18)
    c.setFillColor(colors.HexColor("#0f4c81"))
    c.drawString(x, y, "Career Intelligence Report")
    y -= 24

    draw_text("Professional assessment of resume readiness and internship alignment.")
    y -= 6

    draw_heading("Candidate Profile Summary")
    summary = payload["candidate_summary"]
    draw_text(f"Education: {summary.get('education', 'Not provided')}")
    draw_text(f"Orientation: {summary.get('orientation', 'General')}")
    draw_text(f"Specialization: {summary.get('specialization', 'Generalist')}")
    draw_text(f"Maturity Level: {summary.get('maturity', 'Early Learner')}")
    skills = summary.get("skills", [])
    draw_text(f"Key Skills: {', '.join(skills[:10]) if skills else 'Not detected'}")
    y -= 6

    draw_heading("CV Readiness Score")
    draw_text(f"Overall Score: {payload.get('cv_score', 0)}/100", size=12)
    for label, value in payload.get("cv_breakdown", {}).items():
        draw_text(f"{label}: {value}")
    y -= 6

    draw_heading("Recommended Internship Domain")
    draw_text(f"Primary Domain: {payload.get('recommended_domain', '')}")
    secondary = payload.get("secondary_domain")
    if secondary:
        draw_text(f"Secondary Domain: {secondary}")
    trend = payload.get("trend", {})
    if trend:
        draw_text(f"Market Trend: {trend.get('status', '')} - {trend.get('summary', '')}")
    y -= 6

    draw_heading("Decision Rationale")
    draw_list(payload.get("reasoning", []))
    y -= 6

    draw_heading("Skill Gap & Development Roadmap")
    skill_gap = payload.get("skill_gap", {})
    if skill_gap.get("message"):
        draw_text(skill_gap["message"])
    draw_text("Core Skills:")
    draw_list(skill_gap.get("core", []) or ["No core gaps identified."])
    draw_text("Supporting Skills:")
    draw_list(skill_gap.get("supporting", []) or ["No supporting gaps identified."])
    draw_text("Advanced Skills:")
    draw_list(skill_gap.get("advanced", []) or ["No advanced gaps identified."])
    roadmap = payload.get("roadmap", {})
    if roadmap:
        draw_text(f"Next Focus: {roadmap.get('what', '')}")
        draw_text(f"Why It Matters: {roadmap.get('why', '')}")
        draw_text(f"Employability Impact: {roadmap.get('how', '')}")
    y -= 6

    draw_heading("Resume Improvement Insights")
    improvements = payload.get("improvements", {})
    draw_text("Resume-Level:")
    draw_list(improvements.get("resume_level", []) or ["No resume gaps detected."])
    draw_text("Skill-Level:")
    draw_list(improvements.get("skill_level", []) or ["No skill gaps detected."])
    draw_text("Project-Level:")
    draw_list(improvements.get("project_level", []) or ["No project gaps detected."])
    y -= 6

    draw_heading("Curated Internship Opportunities")
    for opp in payload.get("opportunities", []):
        draw_text(f"{opp.get('title', '')} ({opp.get('platform', '')})")
        if opp.get("reason"):
            draw_text(f"Reason: {opp['reason']}")
        draw_text(f"Apply: {opp.get('url', '')}")
        y -= 4

    y -= 8
    draw_text(payload.get("disclaimer", ""))

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.read()


def _extract_skills_from_input(skills_input) -> list[str]:
    if isinstance(skills_input, list):
        return _normalize_skill_list([str(item) for item in skills_input if item])
    if isinstance(skills_input, str):
        return _standardize_skills(skills_input)
    return []


def _expanded_stack_from_skills(skills: list[str]) -> dict[str, list[str]]:
    expanded = {"core": [], "tools": [], "supporting": [], "advanced": []}
    for user_skill in skills:
        for base_skill, rule in SKILL_EXPANSION_RULES.items():
            if _skill_matches(user_skill, base_skill):
                for key in expanded:
                    for item in rule.get(key, []):
                        if item not in expanded[key]:
                            expanded[key].append(item)
    return expanded


def _domain_specific_skill_gap(
    domain: str, skills: list[str], existing_skill_gap: dict[str, list[str] | str]
) -> dict[str, list[str]]:
    cluster_key = _resolve_cluster_from_domain(domain)
    cluster_defaults = CLUSTER_SKILL_LIBRARY.get(cluster_key, CLUSTER_SKILL_LIBRARY["general_technical"])
    mentor_skills = DOMAIN_MENTOR_DATA.get(domain, {}).get("skills", {})
    expanded = _expanded_stack_from_skills(skills)
    user_set = set(_normalize_skill_list(skills))

    def merge_unique(*groups: list[str]) -> list[str]:
        merged: list[str] = []
        for group in groups:
            for item in group:
                if item and item not in merged:
                    merged.append(item)
        return merged

    def filter_missing(candidates: list[str]) -> list[str]:
        return [item for item in candidates if not any(_skill_matches(item, skill) for skill in user_set)]

    core_candidates = merge_unique(
        existing_skill_gap.get("core", []) if isinstance(existing_skill_gap, dict) else [],
        expanded["core"],
        mentor_skills.get("core", []),
        cluster_defaults.get("core", []),
    )
    tools_candidates = merge_unique(
        existing_skill_gap.get("tools", []) if isinstance(existing_skill_gap, dict) else [],
        expanded["tools"],
        mentor_skills.get("tools", []),
        cluster_defaults.get("supporting", []),
    )
    supporting_candidates = merge_unique(
        existing_skill_gap.get("supporting", []) if isinstance(existing_skill_gap, dict) else [],
        expanded["supporting"],
        mentor_skills.get("supporting", []),
        cluster_defaults.get("supporting", []),
    )
    advanced_candidates = merge_unique(
        existing_skill_gap.get("advanced", []) if isinstance(existing_skill_gap, dict) else [],
        expanded["advanced"],
        mentor_skills.get("advanced", []),
        cluster_defaults.get("advanced", []),
    )

    core = _ensure_min_list(filter_missing(core_candidates), 4, cluster_defaults.get("core", []))
    tools = _ensure_min_list(filter_missing(tools_candidates), 4, cluster_defaults.get("supporting", []))
    supporting = _ensure_min_list(filter_missing(supporting_candidates), 4, cluster_defaults.get("supporting", []))
    advanced = _ensure_min_list(filter_missing(advanced_candidates), 3, cluster_defaults.get("advanced", []))

    return {"core": core[:4], "tools": tools[:4], "supporting": supporting[:4], "advanced": advanced[:3]}


def _roadmap_stages_from_skill_gap(domain: str, skill_gap: dict[str, list[str]]) -> dict[str, list[str]]:
    core = skill_gap.get("core", [])
    tools = skill_gap.get("tools", [])
    supporting = skill_gap.get("supporting", [])
    advanced = skill_gap.get("advanced", [])

    stage1 = [
        f"Week 1: Build working proficiency in {core[0]} through targeted exercises." if core else "Week 1: Build working proficiency in key foundational concepts.",
        f"Week 2: Implement guided tasks in {core[1]} and review edge cases." if len(core) > 1 else "Week 2: Implement guided tasks and review edge cases.",
        f"Week 3: Practice {tools[0]} in a reproducible workflow." if tools else "Week 3: Practice a core tool in a reproducible workflow.",
        f"Week 4: Deliver a technical checkpoint summarizing {supporting[0]} learnings." if supporting else "Week 4: Deliver a technical checkpoint and mentor review.",
    ]
    stage2 = [
        f"Week 5: Build a mini-project combining {core[0]} and {tools[0]}." if core and tools else "Week 5: Build a mini-project with core stack integration.",
        f"Week 6: Add testing and logging for {domain.lower()} workflows.",
        f"Week 7: Extend project with {supporting[0]} and measurable outcomes." if supporting else "Week 7: Extend project with measurable outcomes.",
        f"Week 8: Publish project documentation and architecture notes.",
    ]
    stage3 = [
        f"Week 9: Implement advanced feature using {advanced[0]}." if advanced else "Week 9: Implement one advanced feature.",
        f"Week 10: Build portfolio narrative focused on {domain.lower()} impact.",
        f"Week 11: Practice interview scenarios on {core[0]} and project trade-offs." if core else "Week 11: Practice project deep-dive interview scenarios.",
        f"Week 12: Finalize resume and apply to targeted {domain} internships.",
    ]

    return {
        "Stage 1 - Foundation (Weeks 1-4)": stage1,
        "Stage 2 - Practical Application (Weeks 5-8)": stage2,
        "Stage 3 - Internship Preparation (Weeks 9-12)": stage3,
    }


def _study_plan_from_roadmap(roadmap: dict[str, list[str]]) -> dict[str, list[str]]:
    week_lines: list[str] = []
    for _stage, tasks in roadmap.items():
        week_lines.extend(tasks[:4])
    week_lines = week_lines[:12]
    if len(week_lines) < 12:
        week_lines = _ensure_min_list(
            week_lines,
            12,
            [
                "Week 1: Strengthen technical foundations.",
                "Week 2: Build practical exercises.",
                "Week 3: Implement core workflows.",
                "Week 4: Review and improve project quality.",
                "Week 5: Build mini-project milestone.",
                "Week 6: Add testing and validation.",
                "Week 7: Improve architecture and modularity.",
                "Week 8: Document technical decisions.",
                "Week 9: Add advanced capability.",
                "Week 10: Prepare portfolio artifacts.",
                "Week 11: Practice interview case studies.",
                "Week 12: Submit internship applications.",
            ],
        )
    return {
        "Month 1": week_lines[0:4],
        "Month 2": week_lines[4:8],
        "Month 3": week_lines[8:12],
    }


def _project_path_for_domain(domain: str, skills: list[str], existing_projects: dict[str, str]) -> dict[str, str]:
    if existing_projects and all(existing_projects.get(k) for k in ["Beginner", "Intermediate", "Advanced", "Industry-Level"]):
        return existing_projects

    skill_hint = skills[0] if skills else domain.lower()
    domain_lower = domain.lower()
    if "data" in domain_lower or "analyst" in domain_lower:
        return {
            "Beginner": f"Analyze a public dataset using {skill_hint} and publish KPI-focused insights.",
            "Intermediate": "Build an end-to-end analytics dashboard using SQL + Python + Power BI/Tableau.",
            "Advanced": "Implement forecasting or classification with robust validation and business interpretation.",
            "Industry-Level": "Design a data pipeline with ETL, quality checks, dashboarding, and deployment notes.",
        }
    if "ux" in domain_lower or "design" in domain_lower or "graphic" in domain_lower:
        return {
            "Beginner": "Create a mobile app UX flow with wireframes, prototype, and usability test summary.",
            "Intermediate": "Design a multi-screen product feature with design system tokens and interaction specs.",
            "Advanced": "Run a user-research-backed redesign and measure usability improvements.",
            "Industry-Level": "Deliver a full UX case study from problem framing to validated prototype iteration.",
        }
    return {
        "Beginner": f"Build a CRUD application using {skill_hint} with authentication and input validation.",
        "Intermediate": "Develop REST APIs with database integration, testing, and error observability.",
        "Advanced": "Implement scalable architecture features (caching, background jobs, and role-based access).",
        "Industry-Level": "Ship a production-style service with CI/CD, monitoring, and deployment documentation.",
    }


def _normalize_reasoning(why_input) -> list[str]:
    if isinstance(why_input, list):
        lines = [str(item).strip() for item in why_input if str(item).strip()]
        return lines[:4]
    if isinstance(why_input, str) and why_input.strip():
        return [why_input.strip()]
    return []


def _sanitize_career_report_payload(payload: dict) -> dict:
    domain = (payload.get("predicted_domain") or payload.get("recommended_domain") or "").strip()
    if not domain:
        domain = "Software Engineer"
    skills = _extract_skills_from_input(payload.get("skills", ""))
    why = _normalize_reasoning(payload.get("why", []))
    skill_gap_raw = payload.get("skill_gap", {}) if isinstance(payload.get("skill_gap", {}), dict) else {}
    skill_gap = _domain_specific_skill_gap(domain, skills, skill_gap_raw)

    roadmap_in = payload.get("roadmap", {}) if isinstance(payload.get("roadmap", {}), dict) else {}
    stage_names = [name.lower() for name in roadmap_in.keys()]
    has_structured = any("week" in " ".join(roadmap_in.get(k, [])).lower() for k in roadmap_in)
    if not roadmap_in or not has_structured or any("not available" in name for name in stage_names):
        roadmap = _roadmap_stages_from_skill_gap(domain, skill_gap)
    else:
        roadmap = roadmap_in

    projects_in = payload.get("projects", {}) if isinstance(payload.get("projects", {}), dict) else {}
    projects = _project_path_for_domain(domain, skills, projects_in)
    videos = payload.get("videos", {}) if isinstance(payload.get("videos", {}), dict) else {}
    study_plan_in = payload.get("study_plan", {}) if isinstance(payload.get("study_plan", {}), dict) else {}
    study_plan = study_plan_in if study_plan_in else _study_plan_from_roadmap(roadmap)

    if not why:
        skill_preview = ", ".join(skills[:3]) if skills else "detected skills"
        why = [
            f"{domain} is selected due to direct alignment with {skill_preview}.",
            "The roadmap emphasizes production-grade project execution and internship readiness milestones.",
        ]

    return {
        "education": payload.get("education", ""),
        "skills": ", ".join(skills) if skills else payload.get("skills", ""),
        "predicted_domain": domain,
        "why": why,
        "skill_gap": skill_gap,
        "roadmap": roadmap,
        "videos": videos,
        "projects": projects,
        "study_plan": study_plan,
    }


def _generate_career_report_pdf(payload: dict) -> bytes:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.pdfgen import canvas
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("PDF report generation requires reportlab.") from exc

    payload = _sanitize_career_report_payload(payload)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    x = 50
    y = height - 60

    def draw_heading(text: str):
        nonlocal y
        c.setFont("Helvetica-Bold", 14)
        c.setFillColor(colors.HexColor("#0b2c4d"))
        c.drawString(x, y, text)
        y -= 18

    def draw_text(text: str, size: int = 10, color="#1f2937"):
        nonlocal y
        c.setFont("Helvetica", size)
        c.setFillColor(colors.HexColor(color))
        for line in _wrap_lines(text):
            c.drawString(x, y, line)
            y -= 14

    def draw_list(items: list[str]):
        nonlocal y
        for item in items:
            for line in _wrap_lines(f"- {item}"):
                c.drawString(x, y, line)
                y -= 14

    def ensure_space(min_space: int = 40):
        nonlocal y
        if y < min_space:
            c.showPage()
            y = height - 60

    c.setFont("Helvetica-Bold", 18)
    c.setFillColor(colors.HexColor("#0f4c81"))
    c.drawString(x, y, "AI Internship Career Development Report")
    y -= 24

    draw_text("Personalized roadmap and skill development plan based on your profile.")
    y -= 6

    draw_heading("1. User Input")
    draw_text(f"Education: {payload.get('education', 'Profile-submitted education context')}")
    draw_text(f"Skills: {payload.get('skills', 'Profile-submitted technical skills')}")
    y -= 6

    draw_heading("2. Predicted Internship Domain")
    draw_text(payload.get("predicted_domain", "Software Engineer"))
    y -= 6

    draw_heading("3. Why This Recommendation Makes Sense")
    draw_list(payload.get("why", []))
    y -= 6

    draw_heading("4. Skill Gap Analysis")
    skill_gap = payload.get("skill_gap", {})
    draw_text("Core Skills:")
    draw_list(skill_gap.get("core", []))
    draw_text("Tools & Frameworks:")
    draw_list(skill_gap.get("tools", []))
    draw_text("Supporting Knowledge:")
    draw_list(skill_gap.get("supporting", []))
    draw_text("Soft Skills:")
    draw_list(skill_gap.get("soft", []) or ["stakeholder communication", "execution discipline", "team collaboration"])
    draw_text("Advanced Skills:")
    draw_list(skill_gap.get("advanced", []))
    y -= 6

    draw_heading("5. Complete Learning Roadmap")
    roadmap = payload.get("roadmap", {})
    for stage, topics in roadmap.items():
        ensure_space()
        draw_text(f"{stage}:")
        draw_list(topics)
        y -= 4
    y -= 6

    draw_heading("6. Recommended Video Resources")
    videos = payload.get("videos", {})
    for stage, items in videos.items():
        ensure_space()
        draw_text(f"{stage}:")
        for item in items:
            title = item.get("title", "YouTube resource")
            link = item.get("link", "")
            draw_text(f"{title} - {link}")
        y -= 4
    y -= 6

    draw_heading("7. Practice Projects")
    projects = payload.get("projects", {})
    draw_text("Beginner:")
    draw_list([projects.get("Beginner", "Build an entry-level project with measurable impact.")])
    draw_text("Intermediate:")
    draw_list([projects.get("Intermediate", "Build an integration project with testing and documentation.")])
    draw_text("Advanced:")
    draw_list([projects.get("Advanced", "Build a scalable solution with architecture rationale.")])
    draw_text("Industry-Level:")
    draw_list([projects.get("Industry-Level", "Deliver a production-grade capstone with deployment artifacts.")])
    y -= 6

    draw_heading("8. 3-Month Study Plan")
    study_plan = payload.get("study_plan", {})
    for month, weeks in study_plan.items():
        ensure_space()
        draw_text(f"{month}:")
        draw_list(weeks)
        y -= 4

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.read()


def _analyze_from_insights(insights: ResumeInsights) -> dict:
    education = insights.education
    standardized_skills = _standardize_skills(" ".join(insights.skills))
    normalized_education = normalize_education(education)
    profile = _profile_intelligence(education, standardized_skills)

    ranking = _rank_domains(
        _model,
        _domain_skill_map,
        profile.education_level,
        standardized_skills,
        normalized_education,
    )
    domain = ranking[0]["domain"]
    match_level = _qualitative_match(ranking[0]["final_score"])
    opportunities = _build_opportunities(domain, profile.experience_tier, profile.specialization, standardized_skills)

    why = _build_explanations(domain, standardized_skills, profile.education_level, ranking)
    cluster_key = ranking[0].get("dominant_cluster") or _resolve_cluster_from_domain(domain)
    suggested_skills = _expand_skill_pathway(_domain_skill_map, domain, cluster_key, standardized_skills)
    skill_gap = _skill_gap_analysis(_domain_skill_map, domain, standardized_skills, cluster_key, suggested_skills)
    roadmap = _career_roadmap(profile.experience_tier, profile.specialization, domain)
    career_roadmap = _roadmap_from_suggested_skills(domain, suggested_skills, standardized_skills)
    roadmap = _roadmap_summary(domain, career_roadmap)
    reasoning = _reasoning_summary(domain, ranking, cluster_key)
    contract = _validate_growth_contract(domain, reasoning, suggested_skills, career_roadmap)
    domain = contract["recommended_domain"]
    reasoning = contract["reasoning"]
    suggested_skills = contract["suggested_skills"]
    career_roadmap = contract["career_roadmap"]
    skill_gap = _skill_gap_analysis(_domain_skill_map, domain, standardized_skills, cluster_key, suggested_skills)
    roadmap = _roadmap_summary(domain, career_roadmap)
    top_domains = predict_top_domains_json(_model, normalized_education, " ".join(standardized_skills), top_n=3)
    multi_label = predict_multi_label_domains_json(
        _model, normalized_education, " ".join(standardized_skills), threshold=0.25, top_n=6
    )
    skill_match = _skill_match_score(_domain_skill_map, domain, standardized_skills, top_n=15)
    readiness = _readiness_score(
        skill_match_percent=skill_match["match_score"],
        education_alignment=ranking[0]["edu_score"],
        has_projects=bool(insights.projects),
    )
    mentor = _mentor_output(domain, standardized_skills)
    trend = _trend_insight(domain)
    improvements = resume_improvements(insights)
    interview_prep = _interview_module(domain)
    cv_score, cv_breakdown = score_cv(
        insights,
        market_alignment=ranking[0]["market_score"],
        skill_alignment=ranking[0]["skill_score"],
    )

    return {
        "domain": domain,
        "recommended_domain": domain,
        "match_level": match_level,
        "why": why,
        "reasoning": reasoning,
        "suggested_skills": suggested_skills,
        "skill_gap": skill_gap,
        "skill_gaps": _flat_skill_gaps(skill_gap),
        "match_score": skill_match["match_score"],
        "matched_skills": skill_match["matched_skills"],
        "missing_skills": skill_match["missing_skills"],
        "match_summary": skill_match["summary"],
        "readiness_score": readiness["readiness_score"],
        "evaluation_summary": readiness["evaluation_summary"],
        "roadmap": roadmap,
        "career_roadmap": career_roadmap,
        "top_domains": top_domains["top_domains"],
        "ranked_domains": multi_label["ranked_domains"],
        "mentor": mentor,
        "opportunities": opportunities,
        "trend": trend,
        "cv_score": cv_score,
        "cv_breakdown": cv_breakdown,
        "improvements": improvements,
        "interview_prep": interview_prep,
        "resume_insights": {
            "education": insights.education,
            "skills": insights.skills,
            "projects": insights.projects,
            "tools": insights.tools,
            "certifications": insights.certifications,
            "sections_found": insights.sections_found,
        },
        "profile": {
            "education_level": profile.education_level,
            "experience_tier": profile.experience_tier,
            "maturity": profile.maturity,
            "orientation": profile.orientation,
            "skill_density": profile.skill_density,
            "specialization": profile.specialization,
            "specialization_depth": profile.specialization_depth,
            "intent_summary": profile.intent_summary,
        },
        "alternatives": [item["domain"] for item in ranking[1:]],
        "secondary_domain": ranking[1]["domain"] if len(ranking) > 1 else "",
        "disclaimer": (
            "This platform provides AI-based recommendations and redirects users to official internship "
            "application pages. We do not host or modify job postings."
        ),
    }


def _opportunity_reason(domain: str, specialization: str, skills: list[str]) -> str:
    if specialization != "Generalist":
        return f"Aligned with {specialization.lower()} focus and {domain.lower()} fundamentals."
    if skills:
        key = skills[0]
        return f"Aligned with {key} foundation and {domain.lower()} focus."
    return f"Aligned with {domain.lower()} internship requirements."


def _opportunity_score(domain: str, tier: str, skills: list[str]) -> float:
    base = 0.65
    if tier == "Advanced":
        base += 0.1
    if tier == "Intermediate":
        base += 0.05
    if skills:
        base += min(0.15, 0.02 * len(skills))
    return min(0.98, base)


def _pick_skill_bucket(
    user_skills: list[str], primary: list[str], fallback: list[str], min_count: int
) -> list[str]:
    picked: list[str] = []
    for source in (primary, fallback):
        for item in source:
            if not item:
                continue
            if any(_skill_matches(item, seen) for seen in picked):
                continue
            if any(_skill_matches(user_skill, item) for user_skill in user_skills):
                continue
            picked.append(item)
            if len(picked) >= min_count:
                return picked
    return picked[:min_count]


def _expand_skill_pathway(
    domain_skill_map: dict[str, list[str]],
    domain: str,
    cluster_key: str,
    user_skills: list[str],
) -> dict[str, list[str]]:
    domain_skills = domain_skill_map.get(domain, [])
    strict_defaults = STRICT_DOMAIN_SKILL_MAPPING.get(cluster_key, STRICT_DOMAIN_SKILL_MAPPING["general_technical"])
    cluster_defaults = CLUSTER_SKILL_LIBRARY.get(cluster_key, CLUSTER_SKILL_LIBRARY["general_technical"])
    core_primary = domain_skills[:6] if domain_skills else []
    supporting_primary = domain_skills[6:12] if domain_skills else []
    advanced_primary = domain_skills[12:18] if domain_skills else []

    core = _pick_skill_bucket(
        user_skills,
        strict_defaults.get("core", []) + cluster_defaults.get("core", []),
        core_primary,
        3,
    )
    tools = _pick_skill_bucket(
        user_skills,
        strict_defaults.get("tools", []) + cluster_defaults.get("supporting", []),
        supporting_primary,
        2,
    )
    advanced = _pick_skill_bucket(
        user_skills,
        strict_defaults.get("advanced", []) + cluster_defaults.get("advanced", []),
        advanced_primary,
        1,
    )

    if len(tools) < 2:
        tools = _pick_skill_bucket(
            user_skills,
            tools + supporting_primary,
            strict_defaults.get("tools", []) + cluster_defaults.get("supporting", []),
            2,
        )
    if len(advanced) < 1:
        advanced = _pick_skill_bucket(
            user_skills,
            advanced + advanced_primary,
            strict_defaults.get("advanced", []) + cluster_defaults.get("advanced", []),
            1,
        )

    if not core:
        core = STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["core"][:3]
    if not tools:
        tools = STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["tools"][:2]
    if not advanced:
        advanced = STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["advanced"][:1]
    return {
        "core": core[:3],
        "tools": tools[:2],
        "supporting": tools[:2],
        "advanced": advanced[:1],
    }


def _skill_gap_analysis(
    domain_skill_map: dict[str, list[str]],
    domain: str,
    skills: list[str],
    cluster_key: str | None = None,
    suggested_skills: dict[str, list[str]] | None = None,
) -> dict[str, list[str] | str]:
    cluster = cluster_key or _resolve_cluster_from_domain(domain)
    expanded = suggested_skills or _expand_skill_pathway(domain_skill_map, domain, cluster, skills)
    message = "Missing core skills identified for the recommended domain."
    if len(skills) <= 2:
        message = "Limited input skills detected. Expanded a complete growth path for internship readiness."
    return {
        "core": expanded.get("core", [])[:3],
        "tools": expanded.get("tools", expanded.get("supporting", []))[:2],
        "supporting": expanded.get("tools", expanded.get("supporting", []))[:2],
        "advanced": expanded.get("advanced", [])[:1],
        "message": message,
    }


def _career_roadmap(tier: str, specialization: str, domain: str) -> dict[str, str]:
    if tier == "Beginner":
        return {
            "what": f"Focus on core {domain.lower()} frameworks and build two applied projects.",
            "why": "Internship recruiters prioritize hands-on evidence of fundamentals and project execution.",
            "how": "Projects improve employability by demonstrating readiness for real-world workflows.",
        }
    if tier == "Intermediate":
        return {
            "what": f"Deepen production tooling in {domain.lower()} and practice system design basics.",
            "why": "Teams prefer interns who can contribute beyond tutorials and understand system constraints.",
            "how": "Stronger tooling knowledge translates into faster onboarding and higher internship impact.",
        }
    return {
        "what": f"Lead complex {domain.lower()} projects and deepen architectural decision-making.",
        "why": "Advanced internships value candidates who can own components and guide technical direction.",
        "how": f"Leadership-ready skills expand pathways toward {specialization.lower()} roles.",
    }


def _flat_skill_gaps(skill_gap: dict[str, list[str] | str], limit: int = 8) -> list[str]:
    combined: list[str] = []
    for key in ("core", "tools", "supporting", "advanced"):
        for skill in skill_gap.get(key, []) if isinstance(skill_gap.get(key, []), list) else []:
            if skill not in combined:
                combined.append(skill)
    if combined:
        return combined[:limit]
    return ["programming fundamentals", "project execution", "portfolio building"]


def _build_dynamic_career_roadmap(
    domain: str, skills: list[str], skill_gap: dict[str, list[str] | str]
) -> dict[str, list[str]]:
    gaps = _flat_skill_gaps(skill_gap, limit=9)
    foundation_targets = gaps[:3]
    practice_targets = gaps[3:6] or gaps[:3]
    readiness_targets = gaps[6:9] or gaps[2:5] or gaps[:3]
    user_focus = ", ".join(skills[:2]) if skills else "your current skills"

    foundation = [f"Learn {skill} basics." for skill in foundation_targets]
    practice = [
        f"Build a mini project applying {skill} in {domain.lower()} workflows." for skill in practice_targets[:2]
    ]
    practice.append(f"Practice translating {user_focus} into measurable project outcomes.")
    internship_ready = [
        f"Build one portfolio project that combines {', '.join(readiness_targets[:2])}.",
        f"Prepare resume bullets that show impact in {domain.lower()} projects.",
        f"Apply to {domain} internships and rehearse role-specific interview questions.",
    ]
    return {
        "foundation": foundation,
        "practice": practice,
        "internship_ready": internship_ready,
    }


def _skill_action(skill: str, stage: str) -> str:
    skill_lower = (skill or "").lower()
    if stage == "foundation" and "sql" in skill_lower:
        return "Strengthen SQL queries (joins, subqueries, indexing)."
    if stage == "foundation" and "python" in skill_lower:
        return "Learn Python basics for analytics and automation workflows."
    if stage == "practice" and ("power bi" in skill_lower or "tableau" in skill_lower or "visualization" in skill_lower):
        return "Create dashboards using Power BI or Tableau."
    if stage == "practice":
        return f"Build a mini-project applying {skill} in real workflows."
    if stage == "internship_ready":
        return f"Prepare interview-ready examples showing how you applied {skill}."
    return f"Learn and apply {skill}."


def _roadmap_from_suggested_skills(
    domain: str, suggested_skills: dict[str, list[str]], user_skills: list[str]
) -> dict[str, list[str]]:
    core = suggested_skills.get("core", [])[:3]
    tools = suggested_skills.get("tools", suggested_skills.get("supporting", []))[:2]
    advanced = suggested_skills.get("advanced", [])[:1]
    seed_skill = user_skills[0] if user_skills else domain

    foundation = [_skill_action(skill, "foundation") for skill in core[:2]]
    foundation.append(_skill_action(seed_skill, "foundation"))

    practice = [_skill_action(skill, "practice") for skill in tools[:2]]
    practice.append(f"Build a domain-focused mini project for {domain.lower()} applications.")

    internship_ready = [
        f"Add {domain.lower()} projects and impact metrics to your resume.",
        _skill_action(advanced[0] if advanced else "advanced problem solving", "internship_ready"),
        f"Apply to {domain} internships and practice case-study style interview questions.",
    ]

    return {
        "foundation": foundation[:3] if foundation else ["Learn core technical concepts.", "Practice implementation exercises."],
        "practice": practice[:3] if practice else ["Build two mini projects.", "Demonstrate tool proficiency."],
        "internship_ready": internship_ready[:3]
        if internship_ready
        else ["Prepare resume portfolio.", "Practice interviews and apply to internships."],
    }


def _reasoning_summary(domain: str, ranking: list[dict[str, float]], cluster_key: str) -> str:
    cluster_label = SKILL_DOMAIN_CLUSTERS.get(cluster_key, {}).get("label", "technical")
    reasons: list[str] = [f"Recommended {domain} based on strongest alignment with {cluster_label} skills."]
    if ranking and ranking[0].get("single_skill_override"):
        reasons.append("Single-skill safety rule enforced to keep the domain technically related.")
    if ranking and ranking[0].get("consistency_adjusted"):
        reasons.append("Fallback safety reranking applied due to weak overlap with initial prediction.")
    return " ".join(reasons)


def _validate_growth_contract(
    recommended_domain: str,
    reasoning: str,
    suggested_skills: dict[str, list[str]],
    career_roadmap: dict[str, list[str]],
) -> dict[str, object]:
    domain = recommended_domain or "Software Engineer"
    reason = (reasoning or "").strip() or f"Recommended {domain} based on technical skill alignment."

    core = suggested_skills.get("core", []) if isinstance(suggested_skills, dict) else []
    tools = suggested_skills.get("tools", suggested_skills.get("supporting", [])) if isinstance(suggested_skills, dict) else []
    advanced = suggested_skills.get("advanced", []) if isinstance(suggested_skills, dict) else []
    if len(core) < 3:
        core = _ensure_min_list(core, 3, STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["core"])
    if len(tools) < 2:
        tools = _ensure_min_list(tools, 2, STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["tools"])
    if len(advanced) < 1:
        advanced = _ensure_min_list(advanced, 1, STRICT_DOMAIN_SKILL_MAPPING["general_technical"]["advanced"])

    foundation = career_roadmap.get("foundation", []) if isinstance(career_roadmap, dict) else []
    practice = career_roadmap.get("practice", []) if isinstance(career_roadmap, dict) else []
    internship_ready = career_roadmap.get("internship_ready", []) if isinstance(career_roadmap, dict) else []
    foundation = _ensure_min_list(foundation, 2, ["Learn core fundamentals.", "Practice foundational exercises."])
    practice = _ensure_min_list(practice, 2, ["Build mini projects.", "Apply tools in practical tasks."])
    internship_ready = _ensure_min_list(
        internship_ready, 2, ["Prepare portfolio and resume.", "Practice interviews and apply to internships."]
    )

    return {
        "recommended_domain": domain,
        "reasoning": reason,
        "suggested_skills": {
            "core": core[:3],
            "tools": tools[:2],
            "supporting": tools[:2],
            "advanced": advanced[:1],
        },
        "career_roadmap": {
            "foundation": foundation,
            "practice": practice,
            "internship_ready": internship_ready,
        },
    }


def _roadmap_summary(domain: str, career_roadmap: dict[str, list[str]]) -> dict[str, str]:
    foundation = career_roadmap.get("foundation", [])
    practice = career_roadmap.get("practice", [])
    ready = career_roadmap.get("internship_ready", [])
    return {
        "what": foundation[0] if foundation else f"Build foundations in {domain.lower()} core skills.",
        "why": practice[0] if practice else "Applied practice strengthens internship readiness.",
        "how": ready[0] if ready else "Create portfolio evidence and apply to aligned internships.",
    }

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            insights, source_mode = _extract_profile_from_request(request)
            education = insights.education
            analysis = _analyze_from_insights(insights)

            return render_template(
                "index.html",
                domain=analysis["domain"],
                match_level=analysis["match_level"],
                why=analysis["why"],
                opportunities=analysis["opportunities"],
                roadmap=analysis["roadmap"],
                skill_gap=analysis["skill_gap"],
                mentor=analysis["mentor"],
                trend=analysis["trend"],
                secondary_domain=analysis["secondary_domain"],
                cv_score=analysis["cv_score"],
                cv_breakdown=analysis["cv_breakdown"],
                improvements=analysis["improvements"],
                insights=insights,
                input_mode=source_mode,
                education=education,
                skills=" ".join(insights.skills),
            )
        except ResumeProcessingError as exc:
            return render_template(
                "index.html",
                error=str(exc),
                education=request.form.get("education", ""),
                skills=request.form.get("skills", ""),
            )
        except Exception:
            logger.exception("Prediction failed")
            return render_template(
                "index.html",
                error="Prediction failed. Please try again.",
                education=request.form.get("education", ""),
                skills=request.form.get("skills", ""),
            )

    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        insights, source_mode = _extract_profile_from_request(request)
        education = insights.education
        analysis = _analyze_from_insights(insights)
        analysis["input_mode"] = source_mode
        return jsonify(analysis)
    except ResumeProcessingError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("API prediction failed")
        return jsonify({"error": "Prediction failed. Please try again."}), 500


@app.route("/api/resume-analysis", methods=["POST"])
def api_resume_analysis():
    try:
        resume_text, _input_mode, manual_skills = _extract_resume_text_for_pipeline(request)
        if not resume_text:
            raise ResumeProcessingError("Could not extract resume text from the submitted input.")

        extracted_skills = _extract_skills_from_resume_text(resume_text) + manual_skills
        extracted_skills = _unique_preserve(_normalize_skill_list(extracted_skills))
        if not extracted_skills:
            extracted_skills = ["python", "problem solving", "communication"]

        model_skills = extracted_skills if _has_dictionary_skill_match(extracted_skills) else []
        top_domains = _predict_top_domains_from_input(model_skills, resume_text, top_n=3)
        if len(top_domains) < 3:
            classes = list(_model.named_steps["clf"].classes_)
            for cls in classes:
                if not any(row["domain"] == cls for row in top_domains):
                    top_domains.append({"domain": cls, "confidence": 0.0})
                if len(top_domains) >= 3:
                    break
        top_domains = top_domains[:3]

        primary_domain = str(top_domains[0]["domain"])
        confidence = float(top_domains[0]["confidence"])

        skill_match_percentage, matched_skills, missing_skills, recommended_skills, flat_recommended = _domain_skill_match_breakdown(
            primary_domain, extracted_skills
        )
        if not matched_skills:
            matched_skills = extracted_skills[:3]
        if not missing_skills:
            missing_skills = flat_recommended[:4] or ["system design basics", "project delivery", "testing"]
        readiness_score = _internship_readiness_score(skill_match_percentage, confidence, extracted_skills)
        suggestions, internship_links = _internship_suggestions(top_domains, extracted_skills, matched_skills, missing_skills)
        roi_ranking = _skill_roi_ranking(flat_recommended[:10] or missing_skills[:10])

        response = {
            "extracted_skills": extracted_skills,
            "top_domains": [
                {"domain": item["domain"], "confidence": f"{float(item['confidence']) * 100:.2f}%"}
                for item in top_domains
            ],
            "primary_domain": primary_domain,
            "confidence": f"{confidence * 100:.2f}%",
            "skill_match_percentage": f"{skill_match_percentage}%",
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "recommended_skills": recommended_skills,
            "internship_readiness_score": f"{readiness_score}/100",
            "learning_difficulty_level": _learning_difficulty(skill_match_percentage),
            "salary_estimate": _salary_estimate_for_domain(primary_domain),
            "career_growth_path": _career_growth_path_5y(primary_domain),
            "skill_roi_ranking": roi_ranking,
            "internship_suggestions": suggestions,
            "internship_links": internship_links,
            "probability_breakdown": [
                {"domain": item["domain"], "probability": float(item["confidence"])}
                for item in top_domains
            ],
        }
        return jsonify(response)
    except ResumeProcessingError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Resume analysis pipeline failed")
        return jsonify({"error": "Resume analysis failed. Please try again."}), 500


@app.route("/api/report", methods=["POST"])
def api_report():
    try:
        insights, _source_mode = _extract_profile_from_request(request)
        analysis = _analyze_from_insights(insights)
        payload = _build_report_payload(analysis)
        pdf_bytes = _generate_pdf_report(payload)
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="career-intelligence-report.pdf",
        )
    except ResumeProcessingError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Report generation failed")
        return jsonify({"error": "Report generation failed. Please try again."}), 500


@app.route("/generate-report", methods=["POST"])
def generate_report():
    try:
        if not request.is_json:
            return jsonify({"error": "JSON payload required."}), 400
        payload = request.get_json(force=True)

        pdf_bytes = _generate_career_report_pdf(
            {
                "education": payload.get("education", ""),
                "skills": payload.get("skills", ""),
                "predicted_domain": payload.get("predicted_domain", ""),
                "why": payload.get("why", []),
                "skill_gap": payload.get("skill_gap", {}),
                "roadmap": payload.get("roadmap", {}),
                "videos": payload.get("videos", {}),
                "projects": payload.get("projects", {}),
                "study_plan": payload.get("study_plan", {}),
            }
        )
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="ai-internship-career-report.pdf",
        )
    except ResumeProcessingError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Career report generation failed")
        return jsonify({"error": "Career report generation failed. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True)
