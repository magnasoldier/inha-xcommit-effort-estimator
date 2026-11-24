import re

from backend.schemas import ExtractedSignals

_CODE_BLOCK = re.compile(r"\{code|\{noformat|```")
_STACK_TRACE = re.compile(r"Exception|Traceback|\n\s*at\s|#\d+\s+0x")
_LINK = re.compile(r"https?://")


def extract_signals(description: str) -> ExtractedSignals:
    return ExtractedSignals(
        has_code_block=bool(_CODE_BLOCK.search(description)),
        has_stack_trace=bool(_STACK_TRACE.search(description)),
        desc_word_count=len(description.split()),
        num_links=len(_LINK.findall(description)),
    )


def confidence_warning(title: str, description: str) -> str | None:
    words = len(title.split()) + len(description.split())
    if words < 4:
        return "Very little text: the estimate is unreliable."
    if description.strip() == "":
        return "No description: the estimate uses the title only."
    return None
