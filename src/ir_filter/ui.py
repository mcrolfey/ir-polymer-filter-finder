"""Start the web UI:  irff-ui  [--port 8000] [--no-browser]"""
from __future__ import annotations

import argparse
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(description="IR-Polymer Filter Finder web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import uvicorn
    url = f"http://{a.host}:{a.port}"
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"IR-Polymer Filter Finder: {url}  (Ctrl+C to stop)")
    uvicorn.run("ir_filter.server_api:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
