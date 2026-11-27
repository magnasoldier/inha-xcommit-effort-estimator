ISSUE_TYPES = ("Bug", "Feature", "Improvement", "Task")
PRIORITIES = ("Critical", "High", "Medium", "Low")

DEFAULT_PRIORITY = "Medium"

ISSUE_TYPE_MAP: dict[str, str | None] = {
    "bug": "Bug",
    "new feature": "Feature",
    "feature": "Feature",
    "suggestion": "Feature",
    "story": "Feature",
    "improvement": "Improvement",
    "enhancement": "Improvement",
    "task": "Task",
    "sub-task": "Task",
    "subtask": "Task",
    "technical task": "Task",
    "documentation": "Task",
    "epic": None,
    "test": None,
    "wish": None,
    "question": None,
    "umbrella": None,
}

PRIORITY_MAP: dict[str, str] = {
    "blocker": "Critical",
    "critical": "Critical",
    "highest": "Critical",
    "p1": "Critical",
    "high": "High",
    "p2": "High",
    "major": "Medium",
    "medium": "Medium",
    "normal": "Medium",
    "p3": "Medium",
    "minor": "Low",
    "low": "Low",
    "trivial": "Low",
    "lowest": "Low",
    "p4": "Low",
    "p5": "Low",
}


def canonical_issue_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    return ISSUE_TYPE_MAP.get(raw.strip().lower())


def canonical_priority(raw: str | None) -> str:
    if raw is None:
        return DEFAULT_PRIORITY
    return PRIORITY_MAP.get(raw.strip().lower(), DEFAULT_PRIORITY)
