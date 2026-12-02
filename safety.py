"""Personal-data guard: blocks messages containing personal identifiers before they reach the AI model."""
import re

PATTERNS = {
    "Aadhaar number": re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    "phone number": re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{9}(?!\d)"),
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "PAN number": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
}


def find_personal_data(text: str) -> list[str]:
    """Return the kinds of personal data found in text (empty list if none)."""
    found = []
    for kind, pat in PATTERNS.items():
        if pat.search(text):
            found.append(kind)
    # an Aadhaar match also looks like digits; avoid reporting it twice as a phone number
    if "Aadhaar number" in found and "phone number" in found:
        if not PATTERNS["phone number"].search(PATTERNS["Aadhaar number"].sub(" ", text)):
            found.remove("phone number")
    return found
