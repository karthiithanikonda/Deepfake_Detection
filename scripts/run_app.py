"""Start the app and open the web page as soon as it is ready. An app that is already running is stopped first.

    python scripts/run_app.py [port]
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never use a proxy for this computer


def is_running(url: str) -> bool:
    """True when this app, and not some other program, answers at the address."""
    try:
        with opener.open(f"{url}/api/health", timeout=5) as answer:
            return "models_ready" in json.load(answer)
    except (OSError, ValueError, TypeError):
        return False


def listening_process(table: str, port: int) -> str | None:
    """The process number in the output of "netstat -ano". The state is not read, because Windows translates it."""
    for line in table.splitlines():
        part = line.split()
        if len(part) >= 5 and part[1] == f"127.0.0.1:{port}" and part[2] == "0.0.0.0:0":
            return part[-1]
    return None


def stop_running_app(url: str, port: int) -> bool:
    if os.name == "nt":
        table = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace",
                               check=False).stdout
        process = listening_process(table, port)
        if process:
            print("The app is already running. It will be started again.", flush=True)
            subprocess.run(["taskkill", "/PID", process, "/F"], capture_output=True, check=False)
            for _ in range(20):
                if not is_running(url):
                    return True
                time.sleep(0.5)
    return False


def open_when_ready(url: str) -> None:
    for _ in range(120):
        if not is_running(url):
            time.sleep(1)
            continue
        print(f"\n  The app is ready: {url}\n  Keep this window open. Closing it or pressing Ctrl+C stops the app.\n",
              flush=True)
        webbrowser.open(url)
        return


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
    url = f"http://127.0.0.1:{port}"
    if is_running(url) and not stop_running_app(url, port):
        raise SystemExit("The app is already running in another window. Close that window, then start again.")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    print("Starting. The first start can take a minute.", flush=True)
    threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
