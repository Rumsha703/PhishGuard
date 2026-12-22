"""Plain-language explanation of an alert. Uses an LLM only if configured."""
import os
import re

SIGNALS = [(r"https?://", "contains a link"), (r"\burgent|immediately|within 24", "pressures you to act quickly"),
           (r"password|verify|login|confirm your", "asks for credentials or account checks"),
           (r"\bwin\b|prize|gift card", "offers a reward"), (r"invoice|payment|overdue", "mentions payment")]


def indicators(redacted_text):
    return [msg for pat, msg in SIGNALS if re.search(pat, redacted_text, re.I)]


def explain(redacted_text, label, probability):
    found = indicators(redacted_text)
    fallback = (f"Classified as {label} ({probability:.0%}). "
                + ("This email " + "; ".join(found) + "." if found else "No common phishing wording found."))
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return fallback
    try:  # only already-redacted text leaves the service
        import anthropic
        reply = anthropic.Anthropic(api_key=key).messages.create(
            model=os.getenv("LLM_MODEL", "claude-sonnet-4-6"), max_tokens=150,
            messages=[{"role": "user", "content":
                       f"A classifier labelled this email {label} ({probability:.0%}). "
                       f"Indicators: {found}. In two plain sentences, tell a non-technical "
                       f"user what to do. Email: {redacted_text[:1500]}"}])
        return reply.content[0].text
    except Exception:
        return fallback
