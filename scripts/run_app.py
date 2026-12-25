"""Start the app and open the web page as soon as it is ready.

    python scripts/run_app.py [port]
"""
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def open_when_ready(url: str) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never use a proxy for this computer
    for _ in range(120):
        try:
            opener.open(f"{url}/api/health", timeout=5).close()
        except OSError:
            time.sleep(1)
            continue
        print(f"\n  The app is ready: {url}\n  Keep this window open. Closing it or pressing Ctrl+C stops the app.\n",
              flush=True)
        webbrowser.open(url)
        return


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    print("Starting. The first start can take a minute.", flush=True)
    threading.Thread(target=open_when_ready, args=(f"http://127.0.0.1:{port}",), daemon=True).start()
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
