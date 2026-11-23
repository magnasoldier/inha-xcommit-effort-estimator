import pytest

from xcommit_core.text import SPECIAL_TOKENS, looks_like_stack_trace, normalize_text

JAVA_BLOCK = (
    "{noformat}java.lang.NullPointerException\n"
    "\tat org.Foo.bar(Foo.java:10)\n"
    "\tat org.Foo.main(Foo.java:5){noformat}"
)
JAVA_BARE = "Crash:\njava.lang.IllegalStateException: boom\n\tat a.B.c(B.java:1)\n\tat a.B.d(B.java:2)\nAfter"
GDB_BARE = (
    "#0  0x00007f3a in my_hash_sort (cs=0x0) at strings/ctype.c:30\n"
    "#1  0x0000556 in ha_innobase::open () at handler.cc:10"
)
PYTHON_BARE = 'Traceback (most recent call last):\n  File "a.py", line 3, in <module>\n    f()\nValueError: x'

CASES = [
    (None, ""),
    ("Fix   the\n\nbug ", "Fix the bug"),
    ("{code:java}int x = 1;{code} then", "[CODE_BLOCK] then"),
    ("{noformat}some log line{noformat}", "[CODE_BLOCK]"),
    ("```\nfoo()\n```", "[CODE_BLOCK]"),
    (JAVA_BLOCK, "[STACK_TRACE]"),
    (JAVA_BARE, "Crash: java.lang.IllegalStateException: boom [STACK_TRACE] After"),
    (GDB_BARE, "[STACK_TRACE]"),
    (PYTHON_BARE, "[STACK_TRACE] ValueError: x"),
    ("see https://jira.mariadb.org/browse/MDEV-123 now", "see [URL] now"),
    ("[the docs|https://x.org/a] here", "the docs [URL] here"),
    ("/usr/local/mysql/bin/mysqld crashed", "[PATH] crashed"),
    ("edit src/main/java/Foo.java and src/main.c", "edit [PATH] and src/main.c"),
    ("fails on 10.6.12 and 10.11", "fails on [VER] and [VER]"),
    ("takes 300 ms", "takes [NUM] ms"),
    ("<p>Hello <b>world</b></p>", "Hello world"),
    ("<script>alert(1)</script>Hi", "Hi"),
    ("a &amp; b", "a & b"),
    ("h2. Steps\n{color:red}red{color} and {{monospace}}", "Steps red and monospace"),
]


@pytest.mark.parametrize(("raw", "expected"), CASES)
def test_normalize_text(raw: str | None, expected: str) -> None:
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "{code:java}int x = 1;{code} then",
        JAVA_BARE,
        "see https://jira.mariadb.org/browse/MDEV-123 now",
        "fails on 10.6.12 and 10.11",
        "h2. Steps\n{color:red}red{color} and {{monospace}}",
    ],
)
def test_normalize_text_is_idempotent(raw: str) -> None:
    once = normalize_text(raw)
    assert normalize_text(once) == once


def test_special_tokens_order() -> None:
    assert SPECIAL_TOKENS == ("[CODE_BLOCK]", "[STACK_TRACE]", "[URL]", "[PATH]", "[VER]", "[NUM]")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("at a.B.c(B.java:1)\nat a.B.d(B.java:2)", True),
        ("at a.B.c(B.java:1)", False),
        (GDB_BARE, True),
        (PYTHON_BARE, True),
        ("plain log line", False),
    ],
)
def test_looks_like_stack_trace(content: str, expected: bool) -> None:
    assert looks_like_stack_trace(content) is expected
