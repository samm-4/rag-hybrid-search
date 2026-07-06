import os
import sys

# Prevent UnicodeEncodeError on Windows terminals
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

# Add both root workspace and backend folder to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Import the FastAPI app created in backend/main.py
from backend.main import app

# Mount static files folder
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")


@app.get("/")
def read_root():
    """Serves the main single-page web app index.html."""
    return FileResponse("frontend/static/index.html")


if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    import time
    import urllib.request

    def open_browser():
        """Poll the backend health endpoint until uvicorn is running, then open browser."""
        api_url = "http://127.0.0.1:8000/health"
        print("[Browser] Waiting for RAG Engine backend to initialize...")
        start_time = time.time()
        while time.time() - start_time < 30:
            try:
                with urllib.request.urlopen(api_url, timeout=1) as response:
                    if response.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        
        print("\n[Browser] Opening http://127.0.0.1:8000 in your default browser...")
        webbrowser.open("http://127.0.0.1:8000")

    # Start browser opener thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start the uvicorn server on port 8000
    frontend_dir = os.path.dirname(os.path.abspath(__file__))
    uvicorn.run("app:app", app_dir=frontend_dir, host="127.0.0.1", port=8000, reload=False)
