import os
import socket
import sys

HOST = "127.0.0.1"


def port_is_free(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def busy_message(port: int) -> str:
    return f"error: port {port} is already in use. Choose another port: make demo PORT=8001"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not args[0].isdigit() or not 0 < int(args[0]) < 65536:
        print("usage: check_port.py <port 1-65535>", file=sys.stderr)
        return 2
    port = int(args[0])
    if port_is_free(port):
        return 0
    print(busy_message(port), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
