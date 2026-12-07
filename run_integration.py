"""Run the live HTTP integration tests against a fresh temporary SQLite database."""

import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import uvicorn

ROOT = Path(__file__).resolve().parent


def main() -> int:
    with TemporaryDirectory(prefix="eri-integration-") as directory, socket.socket() as listener:
        db_path = (Path(directory) / "integration.db").as_posix()
        listener.bind(("127.0.0.1", 0))
        os.environ.update(
            DATABASE_URL=f"sqlite:///{db_path}",
            BACKEND_HOST="127.0.0.1",
            BACKEND_PORT=str(listener.getsockname()[1]),
        )
        # Load database settings only after choosing the isolated test database.
        from database.database import engine

        server = uvicorn.Server(uvicorn.Config("backend.main:app"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]})
        worker.start()
        try:
            return subprocess.run(
                [sys.executable, "-m", "pytest", "tests/test_integration.py"],
                cwd=ROOT,
            ).returncode
        finally:
            server.should_exit = True
            worker.join()
            engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
