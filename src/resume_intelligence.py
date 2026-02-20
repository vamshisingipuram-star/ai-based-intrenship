from __future__ import annotations

from dataclasses import dataclass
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


def extract_text_from_upload(file_storage) -> str:
    filename = (file_storage.filename or "").lower()
    if filename.endswith(".txt"):
        return normalize_text(file_storage.read().decode("utf-8", errors="ignore"))

    if filename.endswith(".pdf"):
        text_chunks = []
        pdf_stream = file_storage.stream
        pdf_stream.seek(0)

        try:
            import pdfplumber

            with pdfplumber.open(pdf_stream) as pdf:
                for page in pdf.pages:
                    text_chunks.append(page.extract_text() or "")
        except ImportError:
            pass
        except Exception:
            text_chunks = []

        if not any(chunk.strip() for chunk in text_chunks):
            pdf_stream.seek(0)
            try:
                from PyPDF2 import PdfReader
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ResumeProcessingError("PDF parsing requires pdfplumber or PyPDF2.") from exc

            reader = PdfReader(pdf_stream)
            for page in reader.pages:
                text_chunks.append(page.extract_text() or "")

        return normalize_text(" ".join(text_chunks))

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
    try:
        from PIL import Image
        from PIL import ImageOps
        import pytesseract
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ResumeProcessingError("Image OCR requires pillow and pytesseract.") from exc

    file_storage.stream.seek(0)
    image = Image.open(file_storage.stream)
    image = ImageOps.exif_transpose(image)
    image = image.convert("L")
    image = ImageOps.autocontrast(image)
    text = pytesseract.image_to_string(image, config="--oem 3 --psm 6")
    return normalize_text(text)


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
    parts = re.split(r"[,/;|•·]", blob)
    skills = [p.strip().lower() for p in parts if p.strip()]
    return list(dict.fromkeys(skills))


def _extract_skills_from_keywords(text: str, skill_keywords: List[str]) -> List[str]:
    if not text or not skill_keywords:
        return []
    text_lower = text.lower()
    normalized_text = re.sub(r"[^a-z0-9+.#/\s]", " ", text_lower)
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
    return list(dict.fromkeys(found))


def _extract_projects(lines: List[str]) -> List[str]:
    projects = []
    for line in lines:
        if len(line.split()) >= 3:
            projects.append(line)
    return projects[:6]


def _extract_education(lines: List[str]) -> str:
    for line in lines:
        lower = line.lower()
        if any(k in lower for k in DEGREE_KEYWORDS):
            return line
    return lines[0] if lines else ""


def parse_resume_text(text: str, skill_keywords: List[str] | None = None) -> ResumeInsights:
    lines = _split_lines(text)
    sections = _collect_section_content(lines)
    sections_found = [k for k, v in sections.items() if v]
    has_structure = len(sections_found) >= 3

    education = _extract_education(sections.get("education", []))
    skills = _extract_skills(sections.get("skills", []))
    if skill_keywords:
        keyword_hits = _extract_skills_from_keywords(text, skill_keywords)
        skills = list(dict.fromkeys(skills + keyword_hits))
    projects = _extract_projects(sections.get("projects", []))
    tools = _extract_skills(sections.get("tools", []))
    certifications = _extract_projects(sections.get("certifications", []))

    return ResumeInsights(
        education=education,
        skills=skills,
        projects=projects,
        tools=tools,
        certifications=certifications,
        sections_found=sections_found,
        has_structure=has_structure,
    )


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
        resume_level.append("Include 1–2 projects that demonstrate applied skills.")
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
