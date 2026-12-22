"""Mask common personal data before text is stored, logged or sent to an LLM."""
import re

PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "CARD": r"\b(?:\d[ -]?){13,16}\b",
    "NI_NUMBER": r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b",
    "PHONE": r"(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)",
}


def redact(text):
    for label, pattern in PATTERNS.items():
        text = re.sub(pattern, f"[{label}]", text, flags=re.I)
    return text
