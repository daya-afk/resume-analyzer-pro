"""Build job-search links (no scraping, no API key needed)."""
import urllib.parse


def _linkedin(role: str, location: str) -> str:
    q = urllib.parse.urlencode({"keywords": role, "location": location})
    return f"https://www.linkedin.com/jobs/search/?{q}"


def _indeed(role: str, location: str) -> str:
    q = urllib.parse.urlencode({"q": role, "l": location})
    return f"https://in.indeed.com/jobs?{q}"


def _naukri(role: str) -> str:
    slug = "-".join(role.lower().replace("/", " ").split())
    return f"https://www.naukri.com/{urllib.parse.quote(slug)}-jobs"


def build_job_links(roles: list, location: str = "India") -> dict:
    roles = [r for r in roles if r]
    return {
        "linkedin": [{"role": r, "location": location, "url": _linkedin(r, location)} for r in roles],
        "indeed": [{"role": r, "location": location, "url": _indeed(r, location)} for r in roles],
        "naukri": [{"role": r, "location": location, "url": _naukri(r)} for r in roles],
    }
