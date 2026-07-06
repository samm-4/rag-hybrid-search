"""
main.py
-------
Root-level entry point for the RAG Web Application.

Running:
  python main.py

This script will:
  1. Add the backend/ folder to the Python path.
  2. Launch the FastAPI server.
  3. Automatically open http://127.0.0.1:8000/ in your default browser.
"""
import os
import sys
import threading
import time
import webbrowser
import uvicorn

# Prevent UnicodeEncodeError on Windows terminals
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

# Add the 'backend' folder to the python path so that imports work correctly
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "backend"))
sys.path.append(BACKEND_DIR)


def open_browser():
    """Poll the backend health endpoint until it is ready, then open the browser."""
    import urllib.request
    api_url = "http://127.0.0.1:8000/health"
    print("[Browser] Waiting for RAG Engine backend server to initialize...")
    
    # Poll for up to 30 seconds
    start_time = time.time()
    while time.time() - start_time < 30:
        try:
            with urllib.request.urlopen(api_url, timeout=1) as response:
                if response.status == 200:
                    break
        except Exception:
            pass
        time.sleep(0.5)
        
    frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "frontend", "index.html"))
    url = "file://" + frontend_path.replace("\\", "/")
    print(f"\n[Browser] RAG Engine is ready! Opening frontend interface...")
    webbrowser.open(url)


def main():
    # Start browser opener thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start the FastAPI server on port 8000
    print("=== Starting RAG Hybrid Search Web Application ===")
    uvicorn.run("main:app", app_dir=BACKEND_DIR, host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
