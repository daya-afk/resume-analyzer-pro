"""
Resume analysis.

* With ANTHROPIC_API_KEY set  -> Claude writes the review (source = "claude").
* Without a key / on error    -> local rule-based review (source = "local").
"""
import json
import logging
import re

from django.conf import settings

from .skills import detect_sections, find_skills

logger = logging.getLogger(__name__)

MAX_RESUME_CHARS = 12000
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(\+?\d[\d\s\-()]{8,}\d)")


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).rstrip("`").strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in AI response")
    return json.loads(raw[start:end + 1])


def _as_list(value) -> list:
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize(data: dict, fallback_skills: list) -> dict:
    try:
        score = max(0, min(100, int(float(data.get("score", 0)))))
    except (TypeError, ValueError):
        score = 0
    return {
        "summary": str(data.get("summary", "")).strip(),
        "score": score,
        "experience_level": str(data.get("experience_level", "N/A")).strip() or "N/A",
        "strengths": _as_list(data.get("strengths")),
        "weaknesses": _as_list(data.get("weaknesses")),
        "suggested_improvements": _as_list(data.get("suggested_improvements")),
        "job_roles": _as_list(data.get("job_roles"))[:5],
        "keywords": _as_list(data.get("keywords")) or fallback_skills[:12],
        "ats_feedback": str(data.get("ats_feedback", "")).strip(),
    }


def analyze_with_claude(resume_text: str, detected_skills: list) -> dict:
    import anthropic  # imported lazily so the app still runs if the SDK is missing

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    prompt = f"""You are an expert resume reviewer and career coach.
Analyze the resume below and reply with ONE valid JSON object only (no markdown, no commentary).

Skills already detected by a keyword scanner (may be incomplete): {", ".join(detected_skills) or "none"}

Resume:
\"\"\"
{resume_text[:MAX_RESUME_CHARS]}
\"\"\"

Return exactly this structure:
{{
  "summary": "2-3 sentence professional summary of the candidate",
  "score": <integer 0-100 for overall resume quality>,
  "experience_level": "Fresher | Junior | Mid-Level | Senior | Lead",
  "strengths": ["3-5 specific strengths"],
  "weaknesses": ["3-5 specific weaknesses"],
  "suggested_improvements": ["3-5 concrete, actionable improvements"],
  "job_roles": ["5 best-matched job roles"],
  "keywords": ["8-12 key skills/keywords found in the resume"],
  "ats_feedback": "1-2 sentences on ATS (applicant tracking system) friendliness"
}}"""

    message = client.messages.create(
        model=settings.CLAUDE_MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
    return _normalize(_extract_json(text), detected_skills)


def analyze_locally(resume_text: str, detected_skills: list) -> dict:
    """Rule-based fallback review."""
    sections = detect_sections(resume_text)
    words = len(re.findall(r"\w+", resume_text))
    has_email = bool(EMAIL_RE.search(resume_text))
    has_phone = bool(PHONE_RE.search(resume_text))
    has_numbers = len(re.findall(r"\b\d+(?:\.\d+)?\s?%|\b\d{2,}\b", resume_text)) >= 3

    score = 30
    score += 8 * sum(sections.values())
    score += min(len(detected_skills), 10) * 2
    score += 5 if has_email else 0
    score += 3 if has_phone else 0
    score += 4 if has_numbers else 0
    score += 5 if 250 <= words <= 900 else 0
    score = min(score, 95)

    strengths, weaknesses, improvements = [], [], []
    if len(detected_skills) >= 8:
        strengths.append(f"Broad technical skill set ({len(detected_skills)} skills detected).")
    if sections["Projects"]:
        strengths.append("Includes a projects section that shows practical work.")
    if sections["Education"]:
        strengths.append("Education details are present.")
    if has_email and has_phone:
        strengths.append("Contact details (email and phone) are present.")
    if not strengths:
        strengths.append("Resume text is readable and parseable by software.")

    for name, present in sections.items():
        if not present:
            weaknesses.append(f"No clear '{name}' section detected.")
            improvements.append(f"Add a clearly labelled '{name}' section.")
    if len(detected_skills) < 5:
        weaknesses.append("Few recognisable technical skills found.")
        improvements.append("List your tools, languages and frameworks explicitly in a Skills section.")
    if not has_numbers:
        weaknesses.append("Little quantified impact (numbers, percentages, results).")
        improvements.append("Quantify achievements, e.g. 'improved accuracy by 12%' or 'served 500+ users'.")
    if words < 200:
        weaknesses.append("Resume looks short; more detail would help.")
    elif words > 1000:
        weaknesses.append("Resume is long; aim for 1-2 pages.")
    if not weaknesses:
        weaknesses.append("No major structural problems found by the local checker.")
    if not improvements:
        improvements.append("Tailor keywords to each job description you apply for.")

    level = "Fresher" if not sections["Experience"] else "Junior"
    return {
        "summary": (
            f"Resume with {len(detected_skills)} detected skills and "
            f"{sum(sections.values())}/{len(sections)} standard sections. "
            "(Local analysis - add an Anthropic API key for a full AI review.)"
        ),
        "score": score,
        "experience_level": level,
        "strengths": strengths[:5],
        "weaknesses": weaknesses[:5],
        "suggested_improvements": improvements[:5],
        "job_roles": [],  # filled from the ML job matcher
        "keywords": detected_skills[:12],
        "ats_feedback": "Use standard headings, plain formatting and role-specific keywords for better ATS parsing.",
    }


def analyze_resume(resume_text: str) -> dict:
    detected = find_skills(resume_text)
    if settings.ANTHROPIC_API_KEY:
        try:
            result = analyze_with_claude(resume_text, detected)
            result["source"] = "claude"
            result["model"] = settings.CLAUDE_MODEL
            return result
        except Exception as exc:  # network, auth, bad JSON ... never break the app
            logger.warning("Claude analysis failed, using local analyzer: %s", exc)
            result = analyze_locally(resume_text, detected)
            result["source"] = "local"
            result["warning"] = f"Claude analysis failed ({type(exc).__name__}); showing local analysis instead."
            return result
    result = analyze_locally(resume_text, detected)
    result["source"] = "local"
    return result
