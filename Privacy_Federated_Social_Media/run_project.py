import subprocess
import time
import webbrowser
import os
import sys

def run_project():
    print("Starting Privacy-Centric Social Media Project...")

    # create a log directory
    if not os.path.exists("logs"):
        os.makedirs("logs")

    # Start Backend
    print("Starting Backend API (port 8000)...")
    backend_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"],
        # stdout=open("logs/backend.log", "w"),
        # stderr=subprocess.STDOUT
        # Letting output flow to console for now to see errors, or maybe mix them.
        # Actually better to keep them separate or just let them print to console if the user runs this.
        # For this script, let's just let them share stdout/stderr for simplicity in the terminal 
        # but prefixing might be hard. Let's just spawn them.
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == 'win32' else 0
    )

    # Start Frontend
    print("Starting Frontend Server (port 8080)...")
    frontend_process = subprocess.Popen(
        [sys.executable, "-m", "http.server", "8080", "--directory", "frontend"],
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == 'win32' else 0
    )

    print("\n" + "="*50)
    print("Backend is running at: http://localhost:8000")
    print("Frontend is running at: http://localhost:8080")
    print("="*50 + "\n")

    # Give it a moment to start
    time.sleep(2)

    # Open browser
    try:
        webbrowser.open("http://localhost:8080")
    except Exception as e:
        print(f"Could not open browser: {e}")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping services...")
        backend_process.terminate()
        frontend_process.terminate()
        print("Services stopped.")

if __name__ == "__main__":
    # Check if we are in the right directory
    if not os.path.exists("api.py") or not os.path.exists("frontend"):
        print("Error: Please run this script from the project root directory (containing api.py and frontend/).")
    else:
        run_project()
