import socket
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_port  # noqa: E402


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_free_port_passes(capsys: pytest.CaptureFixture) -> None:
    port = free_port()
    assert check_port.port_is_free(port)
    assert check_port.main([str(port)]) == 0
    assert capsys.readouterr().err == ""


def test_taken_port_fails_with_one_line_hint(capsys: pytest.CaptureFixture) -> None:
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        assert not check_port.port_is_free(port)
        assert check_port.main([str(port)]) == 1
    message = capsys.readouterr().err.strip()
    assert "\n" not in message
    assert f"port {port} is already in use" in message
    assert "PORT=" in message


@pytest.mark.parametrize("argument", [[], ["abc"], ["0"], ["70000"], ["1", "2"]])
def test_bad_arguments_are_rejected(argument: list[str]) -> None:
    assert check_port.main(argument) == 2
