import re

URGENT_KEYWORDS = [
    "urgent", "asap", "immediately", "down", "not working", "unable",
    "error", "failed", "failure", "can't", "cannot", "blocked",
    "outage", "incident", "critical", "payment failed", "chargeback"
]

def clean_text(s: str) -> str:
    """Lightweight cleaner for TF-IDF text classification."""
    if s is None:
        return ""
    s = str(s).lower().strip()

    # Replace URLs/emails
    s = re.sub(r"(https?://\S+|www\.\S+)", " URL ", s)
    s = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " EMAIL ", s)

    # Keep basic characters
    s = re.sub(r"[^a-z0-9\s\.\,\!\?\-\_]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def priority_tag(text: str) -> str:
    t = clean_text(text)
    return "urgent" if any(k in t for k in URGENT_KEYWORDS) else "normal"

def needs_human_review(confidence: float, threshold: float = 0.60) -> bool:
    return confidence < threshold

def routing_decision(pred_label: str, confidence: float, threshold: float, text: str):
    priority = priority_tag(text)
    if needs_human_review(confidence, threshold):
        return "NEEDS_HUMAN_REVIEW", priority
    return pred_label, priority