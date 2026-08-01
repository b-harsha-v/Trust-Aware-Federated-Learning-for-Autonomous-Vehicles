import os
import sys
import subprocess
import time
import webbrowser
from threading import Thread

def install_and_import(package_name, import_name=None):
    """
    Checks if a package is installed. If not, installs it via pip.
    """
    if import_name is None:
        import_name = package_name
        
    try:
        __import__(import_name)
        print(f"[✓] {package_name} is already installed.")
    except ImportError:
        print(f"[!] {package_name} is missing. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
            print(f"[✓] {package_name} installed successfully.")
        except Exception as e:
            print(f"[-] Error installing {package_name}: {e}")
            sys.exit(1)

def check_dependencies():
    print("Checking system dependencies...")
    # Standard numerical/ML stack
    install_and_import("numpy")
    install_and_import("pandas")
    install_and_import("scikit-learn", "sklearn")
    
    # Web API stack
    install_and_import("fastapi")
    install_and_import("uvicorn")
    print("All dependencies checked and satisfied.\n")

def open_browser():
    """
    Waits 1.5 seconds for the server to spin up, then opens the dashboard in the default browser.
    """
    time.sleep(1.5)
    url = "http://127.0.0.1:8000"
    print(f"\nLaunching web browser to: {url}")
    webbrowser.open(url)

if __name__ == "__main__":
    check_dependencies();
    
    # Verify dataset exists before starting
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "AV-GPS-Dataset-1.csv")
    if not os.path.exists(csv_path):
        print(f"[-] Error: Could not locate dataset at {csv_path}")
        print("Please ensure the dataset has been downloaded and resides in: data/AV-GPS-Dataset-1.csv")
        sys.exit(1)
        
    # Start browser opener in a separate thread so it doesn't block the server starting
    Thread(target=open_browser, daemon=True).start()
    
    # Start FastAPI server via Uvicorn
    import uvicorn
    print("Starting uvicorn server on http://127.0.0.1:8000...")
    try:
        uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\nServer stopped by user.")
