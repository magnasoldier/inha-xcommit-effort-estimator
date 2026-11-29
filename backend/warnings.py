MIN_TOKENS = 4
MAX_OOV_RATIO = 0.7


def confidence_warning(token_count: int, description: str, oov_ratio: float) -> str | None:
    if token_count < MIN_TOKENS:
        return "Very little text: the estimate is unreliable."
    if description.strip() == "":
        return "No description: the estimate uses the title only."
    if oov_ratio > MAX_OOV_RATIO:
        return "Most words are unknown to the model: the estimate is unreliable."
    return None
