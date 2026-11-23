import html
import re

CODE_BLOCK = "[CODE_BLOCK]"
STACK_TRACE = "[STACK_TRACE]"
URL = "[URL]"
PATH = "[PATH]"
VER = "[VER]"
NUM = "[NUM]"

SPECIAL_TOKENS: tuple[str, ...] = (CODE_BLOCK, STACK_TRACE, URL, PATH, VER, NUM)

JAVA_FRAME = r"[ \t]*at [\w$.<>/]+\(.*\)[ \t]*"
GDB_FRAME = r"[ \t]*#\d+[ \t]+(?:0x[0-9a-fA-F]+[ \t]+in[ \t]+)?\S+.*[ \t]at[ \t]\S+.*"
PYTHON_TRACEBACK_HEADER = "Traceback (most recent call last):"

JAVA_FRAME_LINE = re.compile(r"\s*at [\w$.<>/]+\(.*\)\s*")
GDB_FRAME_LINE = re.compile(r"\s*#\d+\s+(?:0x[0-9a-fA-F]+\s+in\s+)?\S+.*\sat\s\S+.*")

SCRIPT_STYLE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
HTML_TAG = re.compile(r"</?(?!(?:c?init|module|lambda|anonymous)>)[A-Za-z!][^<>]*>")

CODE_BLOCKS = re.compile(
    r"\{code(?::[^}]*)?\}(.*?)\{code\}|\{noformat\}(.*?)\{noformat\}|```(.*?)```",
    re.DOTALL,
)

BARE_JAVA_TRACE = re.compile(rf"(?:^{JAVA_FRAME}(?:\r?\n|\Z)){{2,}}", re.MULTILINE)
BARE_GDB_TRACE = re.compile(rf"(?:^{GDB_FRAME}(?:\r?\n|\Z)){{2,}}", re.MULTILINE)
BARE_PYTHON_TRACE = re.compile(
    rf"^{re.escape(PYTHON_TRACEBACK_HEADER)}[ \t]*(?:\r?\n[ \t]+.*)*", re.MULTILINE
)

JIRA_LINK = re.compile(r"\[([^\]|\[]+)\|https?://[^\]]*\]")
JIRA_TAGS = re.compile(r"\{(?:quote|panel|color)(?::[^}]*)?\}")
JIRA_HEADING = re.compile(r"^h[1-6]\.\s", re.MULTILINE)
URL_PATTERN = re.compile(r"https?://\S+")
PATH_PATTERN = re.compile(r"(?<![\w.\\/-])(?:[A-Za-z]:\\|\.?/)?[\w.-]+(?:[/\\][\w.-]+){2,}")
VERSION_PATTERN = re.compile(r"\bv?\d+(?:\.\d+)+(?:[-_][A-Za-z0-9.]+)?\b")
NUMBER_PATTERN = re.compile(r"\b0x[0-9a-fA-F]+\b|\b\d+\b")
WHITESPACE = re.compile(r"\s+")


def looks_like_stack_trace(content: str) -> bool:
    if PYTHON_TRACEBACK_HEADER in content:
        return True
    lines = content.splitlines()
    java_frames = sum(1 for line in lines if JAVA_FRAME_LINE.fullmatch(line))
    gdb_frames = sum(1 for line in lines if GDB_FRAME_LINE.fullmatch(line))
    return java_frames >= 2 or gdb_frames >= 2


def _strip_html(text: str) -> str:
    text = SCRIPT_STYLE.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    return html.unescape(text)


def _replace_block(match: re.Match[str]) -> str:
    content = next(group for group in match.groups() if group is not None)
    return f" {STACK_TRACE if looks_like_stack_trace(content) else CODE_BLOCK} "


def _replace_bare_traces(text: str) -> str:
    for pattern in (BARE_JAVA_TRACE, BARE_GDB_TRACE, BARE_PYTHON_TRACE):
        text = pattern.sub(f" {STACK_TRACE} ", text)
    return text


def _strip_jira_markup(text: str) -> str:
    text = JIRA_LINK.sub(rf"\1 {URL}", text)
    text = text.replace("{{", "").replace("}}", "")
    text = JIRA_TAGS.sub("", text)
    return JIRA_HEADING.sub("", text)


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = _strip_html(text)
    text = CODE_BLOCKS.sub(_replace_block, text)
    text = _replace_bare_traces(text)
    text = _strip_jira_markup(text)
    text = URL_PATTERN.sub(f" {URL} ", text)
    text = PATH_PATTERN.sub(f" {PATH} ", text)
    text = VERSION_PATTERN.sub(f" {VER} ", text)
    text = NUMBER_PATTERN.sub(f" {NUM} ", text)
    return WHITESPACE.sub(" ", text).strip()
