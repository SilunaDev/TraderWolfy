"""Background launcher for sign-in autostart: python -m astra_lab.service paper|dashboard

Runs without a window, writes to data/service_<name>.log, refuses to start a second copy, and retries after errors
(for example when Windows signs in before the network is up). Ending the process stops it until the next sign-in."""
from __future__ import annotations
import logging, socket, sys, time
from astra_lab.config import DATA

LOCK_PORT = {"paper": 48765, "dashboard": 48766}
RETRY_S = 30


def single_instance(port: int) -> socket.socket | None:
    """Hold a local port as a lock. Windows frees it when the process ends, however it ends."""
    s = socket.socket()
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"): s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try: s.bind(("127.0.0.1", port)); s.listen(1); return s
    except OSError: s.close(); return None


def run_paper() -> None:
    from astra_lab.paper.live import Observer
    Observer().run(0)


def run_dashboard() -> None:
    from http.server import ThreadingHTTPServer
    from astra_lab.report.server import Handler
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()


def main(name: str) -> int:
    DATA.mkdir(exist_ok=True)
    if sys.stderr is None or name in LOCK_PORT: sys.stdout = sys.stderr = open(DATA / f"service_{name}.log", "a", encoding="utf-8", buffering=1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr, force=True)
    lock = single_instance(LOCK_PORT[name])
    if lock is None: logging.warning("%s is already running; this copy exits", name); return 0
    logging.info("SERVICE_START %s", name)
    while True:
        try: {"paper": run_paper, "dashboard": run_dashboard}[name]()
        except Exception: logging.exception("%s stopped; retrying in %ss", name, RETRY_S)
        time.sleep(RETRY_S)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in LOCK_PORT: sys.exit("usage: python -m astra_lab.service paper|dashboard")
    sys.exit(main(sys.argv[1]))
