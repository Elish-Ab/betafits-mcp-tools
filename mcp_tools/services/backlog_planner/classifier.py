"""Classification logic for backlog items."""

import re
from typing import Dict, List, Any

CLASSIFICATION_RULES = {
    "defect": {
        "indicators": [
            "doesn't work", "broken", "bug", "error", "crash", "fix", "issue",
            "wrong", "failed", "not working", "should be", "expected to",
            "supposed to", "not displaying", "missing"
        ],
        "patterns": [
            r"\bdoesn't?\s+work\b", r"\bbroken\b", r"\bbug\b", r"\berror\b",
            r"\bcrash\b", r"\bfix\b", r"\bissue\b", r"\bwrong\b",
            r"\bfailed\b", r"\bnot\s+working\b"
        ],
        "priority": 1
    },
    "user_story": {
        "indicators": [
            "as a user", "as an admin", "as a manager", "as a customer",
            "i want to", "so that i can", "user should be able"
        ],
        "patterns": [
            r"\bas\s+a\s+(user|admin|manager|customer|developer)\b",
            r"\bi\s+want\s+to\b", r"\bso\s+that\s+i\s+can\b"
        ],
        "priority": 2
    },
    "feature": {
        "indicators": [
            "should have", "need to add", "would be great", "feature",
            "capability", "functionality", "implement", "build", "create"
        ],
        "patterns": [
            r"\bshould\s+have\b", r"\bneed\s+to\s+add\b", r"\bfeature\b",
            r"\bimplement\b", r"\bbuild\b", r"\bcreate\b", r"\bnew\s+\w+\b"
        ],
        "priority": 3
    },
    "task": {
        "indicators": [
            "need to", "should", "must", "update", "change", "organize",
            "rearrange", "link", "migrate", "clean up", "configure"
        ],
        "patterns": [
            r"\bneed\s+to\b", r"\bupdate\b", r"\bchange\b", r"\borganize\b",
            r"\blink\b", r"\bmigrate\b", r"\bclean\s+up\b"
        ],
        "priority": 4
    }
}


def classify_item(item: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    """Classify an item into defect/feature/user_story/task."""
    text = item.get("text", "").lower()
    scores = {}
    
    for item_type, rules in CLASSIFICATION_RULES.items():
        score = 0.0
        for pattern in rules["patterns"]:
            if re.search(pattern, text, re.IGNORECASE):
                score += 0.3
        for indicator in rules["indicators"]:
            if indicator.lower() in text:
                score += 0.2
        score = min(score, 1.0)
        scores[item_type] = {"score": score, "priority": rules["priority"]}
    
    best_type = None
    best_confidence = 0.0
    
    for item_type, data in scores.items():
        adjusted_score = data["score"] + (0.1 * (5 - data["priority"]))
        if adjusted_score > best_confidence:
            best_confidence = adjusted_score
            best_type = item_type
    
    if best_confidence < 0.2:
        best_type = "task"
        best_confidence = 0.3
    
    return {
        "type": best_type,
        "confidence": round(best_confidence, 2),
        "scores": {k: round(v["score"], 2) for k, v in scores.items()}
    }


def suggest_priority(item: Dict[str, Any], classification: Dict[str, Any]) -> str:
    """Suggest priority based on content and classification."""
    text = item.get("text", "").lower()
    
    critical_patterns = [
        r"\bcritical\b", r"\burgent\b", r"\basap\b",
        r"\bblocking\b", r"\bcrash\b", r"\bsecurity\b"
    ]
    
    for pattern in critical_patterns:
        if re.search(pattern, text):
            return "critical"
    
    high_patterns = [r"\bhigh\s+priority\b", r"\bimportant\b"]
    for pattern in high_patterns:
        if re.search(pattern, text):
            return "high"
    
    if classification.get("type") == "defect":
        return "medium"
    
    return "low"
