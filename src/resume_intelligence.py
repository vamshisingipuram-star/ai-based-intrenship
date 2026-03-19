from __future__ import annotations

from dataclasses import dataclass
import io
import re
from typing import Dict, List, Tuple


class ResumeProcessingError(Exception):
    pass


SECTION_HEADERS = {
    "education": ["education", "academics", "academic background"],
    "skills": ["skills", "technical skills", "core skills"],
    "projects": ["projects", "project experience", "academic projects"],
    "tools": ["tools", "technologies", "tech stack"],
    "certifications": ["certifications", "certificates", "licenses"],
    "experience": ["experience", "internships", "work experience"],
}

DEGREE_KEYWORDS = [
    "b.tech",
    "btech",
    "b.e",
    "be",
    "b.sc",
    "bsc",
    "bca",
    "bcom",
    "ba",
    "m.tech",
    "mtech",
    "m.sc",
    "msc",
    "mca",
    "mba",
    "phd",
    "doctorate",
    "diploma",
    "polytechnic",
]

EDUCATION_KEYWORDS = [
    "b.tech",
    "btech",
    "b.e",
    "be",
    "b.sc",
    "bsc",
    "bca",
    "m.tech",
    "mtech",
    "m.sc",
    "msc",
    "mca",
    "mba",
    "phd",
    "diploma",
]

PROJECT_KEYWORDS = [
    "project",
    "developed",
    "built",
    "implemented",
    "designed",
    "created",
]

DEFAULT_SKILL_ALIASES: Dict[str, List[str]] = {
    "Python": ["python", "py"],
    "Java": ["java"],
    "C": [" c ", " c,", " c/", "language c", "programming in c"],
    "C++": ["c++", "cpp"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "reactjs", "react.js"],
    "Node.js": ["node.js", "node js", "nodejs", "node"],
    "Express.js": ["express", "express.js", "expressjs"],
    "MongoDB": ["mongodb", "mongo db", "mongo"],
    "PostgreSQL": ["postgresql", "postgres", "postgre sql"],
    "MySQL": ["mysql"],
    "SQL": ["sql", "sqlite"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow", "tensor flow"],
    "PyTorch": ["pytorch", "py torch"],
    "Embedded C": ["embedded c", "embedded-c"],
    "Arduino": ["arduino"],
    "Raspberry Pi": ["raspberry pi", "raspberrypi", "rpi"],
    "MATLAB": ["matlab"],
    "Proteus": ["proteus"],
    "IoT": ["iot", "internet of things"],
    "Robotics": ["robotics", "robotic"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "Natural Language Processing": ["natural language processing", "nlp"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboarding", "tableau visualization"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Docker": ["docker", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab"],
    "REST API": ["rest api", "restful api", "api development", "api"],
    "FastAPI": ["fastapi", "fast api"],
    "Flask": ["flask"],
    "Django": ["django"],
    "Spring Boot": ["spring boot", "springboot"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
}

TECHNOLOGY_REGEX_PATTERNS: Dict[str, str] = {
    "Python": r"\bpython\b",
    "Java": r"\bjava\b",
    "C++": r"\bc\+\+\b|\bcpp\b",
    "JavaScript": r"\bjavascript\b|\bjs\b",
    "TypeScript": r"\btypescript\b|\bts\b",
    "React": r"\breact(?:\.js|js)?\b",
    "Node.js": r"\bnode(?:\.js|js)?\b",
    "Express.js": r"\bexpress(?:\.js|js)?\b",
    "SQL": r"\bsql\b",
    "MySQL": r"\bmysql\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "MongoDB": r"\bmongo(?:db)?\b",
    "Pandas": r"\bpandas\b",
    "NumPy": r"\bnumpy\b",
    "Scikit-learn": r"\bscikit[\s-]?learn\b|\bsklearn\b",
    "TensorFlow": r"\btensorflow\b|\btensor flow\b",
    "PyTorch": r"\bpytorch\b|\bpy torch\b",
    "Machine Learning": r"\bmachine learning\b|\bml\b",
    "Deep Learning": r"\bdeep learning\b|\bdl\b",
    "Natural Language Processing": r"\bnatural language processing\b|\bnlp\b",
    "Data Visualization": r"\bdata visuali[sz]ation\b|\bdashboard(?:ing)?\b|\btableau visualization\b",
    "Power BI": r"\bpower\s?bi\b",
    "Tableau": r"\btableau\b",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "Git": r"\bgit(?:hub|lab)?\b",
    "REST API": r"\brest(?:ful)? api\b|\bapi development\b",
    "FastAPI": r"\bfastapi\b|\bfast api\b",
    "Flask": r"\bflask\b",
    "Django": r"\bdjango\b",
    "Spring Boot": r"\bspring[\s-]?boot\b",
    "AWS": r"\baws\b|\bamazon web services\b",
    "Azure": r"\bazure\b",
}

NORMALIZATION_MAP: Dict[str, str] = {
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "node js": "Node.js",
    "nodejs": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "powerbi": "Power BI",
    "tableau visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
}

COMPOSITE_SKILL_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("power bi", "tableau"), "Data Visualization"),
    (("data visualization", "power bi"), "Data Visualization"),
    (("data visualization", "tableau"), "Data Visualization"),
)

DEFAULT_INTERNSHIP_ROLES: Dict[str, List[str]] = {
    "Embedded Systems Intern": ["Embedded C", "Arduino", "Raspberry Pi", "Proteus", "C", "C++"],
    "IoT Intern": ["IoT", "Arduino", "Raspberry Pi", "Embedded C", "Python"],
    "Robotics Intern": ["Robotics", "Arduino", "Raspberry Pi", "MATLAB", "C++", "Python"],
    "Machine Learning Intern": ["Machine Learning", "Python", "SQL"],
    "Web Development Intern": ["HTML", "CSS", "JavaScript"],
}


@dataclass
class ResumeInsights:
    education: str
    skills: List[str]
    projects: List[str]
    tools: List[str]
    certifications: List[str]
    sections_found: List[str]
    has_structure: bool


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_resume_text(text: str) -> str:
    lowered = (text or "").lower().replace("\u00a0", " ")
    lowered = re.sub(r"[^\w\s+.#/,\-|;]", " ", lowered)
    lowered = re.sub(r"[ \t]+", " ", lowered)
    lowered = re.sub(r"\n{3,}", "\n\n", lowered)
    return lowered.strip()


def _canonical_skill(skill: str) -> str:
    cleaned = normalize_text(skill).lower()
    cleaned = re.sub(r"[^\w+.#/\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    for tokens, mapped in COMPOSITE_SKILL_MAP:
        if all(token in cleaned for token in tokens):
            return mapped
    mapped = NORMALIZATION_MAP.get(cleaned)
    if mapped:
        return mapped
    for canonical, aliases in DEFAULT_SKILL_ALIASES.items():
        variants = {canonical.lower(), *(alias.lower() for alias in aliases)}
        if cleaned in variants:
            return canonical
    return skill.strip().title() if skill.strip() else ""


def _unique_skills(skills: List[str]) -> List[str]:
    unique: List[str] = []
    seen: set[str] = set()
    for skill in skills:
        canonical = _canonical_skill(skill)
        if not canonical:
            continue
        marker = canonical.lower()
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(canonical)
    return unique


def _read_file_bytes(file_storage) -> bytes:
    stream = getattr(file_storage, "stream", file_storage)
    if hasattr(stream, "seek"):
        stream.seek(0)
    data = stream.read()
    if hasattr(stream, "seek"):
        stream.seek(0)
    return data if isinstance(data, bytes) else bytes(data or b"")


def _preprocess_image_for_ocr(image):
    try:
        import cv2
        import numpy as np
        from PIL import Image
        from PIL import ImageOps
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("Image OCR requires pillow, opencv-python, and pytesseract.") from exc

    image = ImageOps.exif_transpose(image).convert("RGB")
    array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray)
    _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresholded)


def _ocr_pil_image(image) -> str:
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("Image OCR requires pytesseract.") from exc

    processed = _preprocess_image_for_ocr(image)
    text = pytesseract.image_to_string(processed, config="--oem 3 --psm 6")
    return normalize_text(text)


def extract_text_from_pdf(file_storage) -> str:
    pdf_bytes = _read_file_bytes(file_storage)
    if not pdf_bytes:
        return ""

    text_parts: List[str] = []

    try:
        import pdfplumber
    except ImportError as exc:
        raise ResumeProcessingError("PDF parsing requires pdfplumber.") from exc

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                if extracted.strip():
                    text_parts.append(extracted)
    except Exception:
        text_parts = []

    if len(normalize_text(" ".join(text_parts))) >= 40:
        return normalize_text(" ".join(text_parts))

    try:
        from pdf2image import convert_from_bytes
    except ImportError as exc:
        raise ResumeProcessingError(
            "Scanned PDF OCR requires pdf2image. Install pdf2image and Poppler for your OS."
        ) from exc

    try:
        images = convert_from_bytes(pdf_bytes, dpi=300, fmt="png")
    except Exception as exc:
        raise ResumeProcessingError(
            "Unable to render PDF pages for OCR. Ensure Poppler is installed and available on PATH."
        ) from exc

    ocr_parts = [_ocr_pil_image(image) for image in images]
    combined = normalize_text(" ".join(part for part in ocr_parts if part))
    return combined or normalize_text(" ".join(text_parts))


def extract_text_from_image(file_storage) -> str:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("Image OCR requires pillow.") from exc

    image_bytes = _read_file_bytes(file_storage)
    if not image_bytes:
        return ""
    image = Image.open(io.BytesIO(image_bytes))
    return _ocr_pil_image(image)


def extract_text_from_upload(file_storage) -> str:
    filename = (file_storage.filename or "").lower()
    if filename.endswith(".txt"):
        return normalize_text(file_storage.read().decode("utf-8", errors="ignore"))

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_storage)

    if filename.endswith(".docx"):
        try:
            import docx
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ResumeProcessingError("DOCX parsing requires python-docx.") from exc

        document = docx.Document(file_storage.stream)
        text = " ".join([p.text for p in document.paragraphs])
        return normalize_text(text)

    raise ResumeProcessingError("Unsupported resume format. Upload PDF, DOCX, or TXT.")


def extract_text_from_image_upload(file_storage) -> str:
    return extract_text_from_image(file_storage)


def _split_lines(text: str) -> List[str]:
    lines = re.split(r"[\r\n]+", text)
    return [normalize_text(line) for line in lines if normalize_text(line)]


def _detect_section(line: str) -> str:
    lower = line.lower()
    for section, headers in SECTION_HEADERS.items():
        if any(header in lower for header in headers):
            return section
    return ""


def _collect_section_content(lines: List[str]) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {key: [] for key in SECTION_HEADERS}
    current = ""
    for line in lines:
        detected = _detect_section(line)
        if detected:
            current = detected
            continue
        if current:
            sections[current].append(line)
    return sections


def _extract_skills(lines: List[str]) -> List[str]:
    blob = " ".join(lines)
    parts = re.split(r"[,/;|]", blob)
    skills = [p.strip() for p in parts if p.strip()]
    return _unique_skills(skills)


def _extract_skills_from_keywords(text: str, skill_keywords: List[str]) -> List[str]:
    if not text or not skill_keywords:
        return []
    normalized_text = re.sub(r"[^a-z0-9+.#/\s]", " ", text.lower())
    found: List[str] = []
    for raw in skill_keywords:
        keyword = (raw or "").strip().lower()
        if not keyword:
            continue
        if re.fullmatch(r"[a-z0-9]+", keyword):
            pattern = r"\b" + re.escape(keyword) + r"\b"
            if re.search(pattern, normalized_text):
                found.append(keyword)
        else:
            if keyword in normalized_text:
                found.append(keyword)
    return _unique_skills(found)


def _extract_regex_skills(text: str) -> List[str]:
    normalized_text = f" {normalize_resume_text(text)} "
    detected: List[str] = []
    for canonical, pattern in TECHNOLOGY_REGEX_PATTERNS.items():
        if re.search(pattern, normalized_text, flags=re.IGNORECASE):
            detected.append(canonical)
    return _unique_skills(detected)


def _extract_keyword_candidates(text: str) -> List[str]:
    normalized_text = normalize_resume_text(text)
    candidates: List[str] = []
    known_terms: List[str] = []
    for canonical, aliases in DEFAULT_SKILL_ALIASES.items():
        known_terms.append(canonical.lower())
        known_terms.extend(alias.lower() for alias in aliases)
    known_terms.extend(term.lower() for term in NORMALIZATION_MAP)
    for tokens, _mapped in COMPOSITE_SKILL_MAP:
        known_terms.extend(tokens)

    for term in sorted(set(known_terms), key=len, reverse=True):
        if not term:
            continue
        if re.search(r"\b" + re.escape(term) + r"\b", normalized_text, flags=re.IGNORECASE):
            candidates.append(term)
    return _unique_skills(candidates)


def _extract_resume_skill_signals(text: str, skill_keywords: List[str] | None = None) -> List[str]:
    signals: List[str] = []
    signals.extend(_extract_regex_skills(text))
    signals.extend(_extract_keyword_candidates(text))
    if skill_keywords:
        signals.extend(_extract_skills_from_keywords(text, skill_keywords))
    return _unique_skills(signals)


def detect_skills(text: str, skills_dict: Dict[str, List[str]] | None = None) -> List[str]:
    if not text:
        return []

    normalized_text = f" {normalize_resume_text(text)} "
    skills_dict = skills_dict or DEFAULT_SKILL_ALIASES
    detected: List[str] = []

    for canonical, aliases in skills_dict.items():
        variants = sorted({canonical, *(aliases or [])}, key=len, reverse=True)
        for variant in variants:
            alias = (variant or "").strip().lower()
            if not alias:
                continue
            if alias.isalnum():
                if re.search(r"\b" + re.escape(alias) + r"\b", normalized_text):
                    detected.append(canonical)
                    break
                continue
            if alias == "c":
                if re.search(r"(?<![a-z0-9+#])c(?![a-z0-9+#])", normalized_text):
                    detected.append(canonical)
                    break
                continue
            if alias in normalized_text:
                detected.append(canonical)
                break

    detected.extend(_extract_regex_skills(text))
    detected.extend(_extract_keyword_candidates(text))
    return _unique_skills(detected)


def _recommended_roles(skills: List[str]) -> List[str]:
    if not skills:
        return []

    scored: List[Tuple[int, str]] = []
    skill_set = set(skills)
    for role, required_skills in DEFAULT_INTERNSHIP_ROLES.items():
        score = sum(1 for skill in required_skills if skill in skill_set)
        if score:
            scored.append((score, role))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [role for _, role in scored[:3]]


def _extract_projects(lines: List[str]) -> List[str]:
    projects = []
    for line in lines:
        lower = line.lower()
        if len(line.split()) >= 3 and any(keyword in lower for keyword in PROJECT_KEYWORDS):
            projects.append(line)
    return projects[:6]


def _extract_education(lines: List[str]) -> str:
    for line in lines:
        lower = line.lower()
        if any(k in lower for k in DEGREE_KEYWORDS):
            return line
    return lines[0] if lines else ""


def _extract_education_keywords(lines: List[str]) -> str:
    for line in lines:
        lower = line.lower()
        if any(keyword in lower for keyword in EDUCATION_KEYWORDS):
            return line
    return ""


def _extract_project_keywords(lines: List[str]) -> List[str]:
    projects: List[str] = []
    for line in lines:
        lower = line.lower()
        if any(keyword in lower for keyword in PROJECT_KEYWORDS) and len(line.split()) >= 3:
            projects.append(line)
    return projects[:6]


def parse_resume_text(text: str, skill_keywords: List[str] | None = None) -> ResumeInsights:
    normalized = normalize_resume_text(text)
    lines = _split_lines(normalized)
    sections = _collect_section_content(lines)
    sections_found = [k for k, v in sections.items() if v]
    has_structure = len(sections_found) >= 3

    education = _extract_education(sections.get("education", []))
    if not education:
        education = _extract_education_keywords(lines)

    section_skills = _extract_skills(sections.get("skills", []))
    project_skills = _extract_resume_skill_signals(" ".join(sections.get("projects", [])), skill_keywords=skill_keywords)
    tool_skills = _extract_resume_skill_signals(" ".join(sections.get("tools", [])), skill_keywords=skill_keywords)
    experience_skills = _extract_resume_skill_signals(" ".join(sections.get("experience", [])), skill_keywords=skill_keywords)
    skills = detect_skills(" ".join(section_skills))
    if skill_keywords:
        keyword_hits = _extract_skills_from_keywords(normalized, skill_keywords)
        skills = _unique_skills(skills + detect_skills(" ".join(keyword_hits)))
    skills = _unique_skills(skills + detect_skills(normalized) + project_skills + tool_skills + experience_skills)

    projects = _extract_projects(sections.get("projects", []))
    if not projects:
        projects = _extract_project_keywords(lines)

    tools = _unique_skills(_extract_skills(sections.get("tools", [])) + tool_skills)
    certifications = _extract_projects(sections.get("certifications", []))

    return ResumeInsights(
        education=education,
        skills=_unique_skills(skills),
        projects=projects,
        tools=tools,
        certifications=certifications,
        sections_found=sections_found,
        has_structure=has_structure,
    )


def build_structured_profile(text: str, skill_keywords: List[str]) -> Dict[str, object]:
    normalized = normalize_resume_text(text)
    insights = parse_resume_text(normalized, skill_keywords=skill_keywords)
    lines = _split_lines(normalized)
    projects = insights.projects or _extract_project_keywords(lines)
    return {
        "education": insights.education or "undergraduate coursework in technical subjects",
        "skills": _unique_skills(insights.skills)[:25],
        "projects": projects[:6],
    }


def resume_parser(file_storage, skills_dict: Dict[str, List[str]] | None = None) -> Dict[str, object]:
    filename = (getattr(file_storage, "filename", "") or "").lower()
    if filename.endswith(".pdf"):
        extracted_text = extract_text_from_pdf(file_storage)
    elif filename.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
        extracted_text = extract_text_from_image(file_storage)
    else:
        extracted_text = extract_text_from_upload(file_storage)

    cleaned_text = normalize_resume_text(extracted_text)
    detected_skills = _unique_skills(detect_skills(cleaned_text, skills_dict=skills_dict))

    return {
        "text": cleaned_text,
        "skills": detected_skills,
        "recommended_internships": _recommended_roles(detected_skills),
    }


def score_cv(
    insights: ResumeInsights,
    market_alignment: float,
    skill_alignment: float,
) -> Tuple[int, Dict[str, int]]:
    tech_strength = min(25, len(insights.skills) * 3 + len(insights.tools) * 2)
    practical = min(25, len(insights.projects) * 5)
    presentation = 10 if insights.has_structure else 4
    presentation += 5 if insights.education else 2
    market = int(25 * (0.6 * market_alignment + 0.4 * skill_alignment))

    total = min(100, tech_strength + practical + presentation + market)
    breakdown = {
        "Technical Strength": tech_strength,
        "Practical Experience": practical,
        "Resume Presentation": presentation,
        "Market Alignment": market,
    }
    return total, breakdown


def resume_improvements(insights: ResumeInsights) -> Dict[str, List[str]]:
    resume_level = []
    if not insights.education:
        resume_level.append("Add a clear education section with degree and institution.")
    if not insights.projects:
        resume_level.append("Include 1-2 projects that demonstrate applied skills.")
    if not insights.has_structure:
        resume_level.append("Organize the resume into clear sections (Education, Skills, Projects).")

    skill_level = []
    if len(insights.skills) < 4:
        skill_level.append("Expand technical skills to cover core tools and frameworks.")

    project_level = []
    if len(insights.projects) < 2:
        project_level.append("Add project descriptions that highlight impact and tools used.")

    return {
        "resume_level": resume_level,
        "skill_level": skill_level,
        "project_level": project_level,
    }
