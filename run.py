"""
Application Runner Script
Checks for preset data and starts the FastAPI Uvicorn server.
"""

import os
import sys
import subprocess

def check_and_generate_presets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    presets_indicator = os.path.join(base_dir, "backend", "data", "presets", "bengaluru", "t1.png")
    
    if not os.path.exists(presets_indicator):
        print("Preset data not detected. Launching synthetic image generator...")
        generator_path = os.path.join(base_dir, "backend", "data", "generate_presets.py")
        try:
            # Use current python executable to run the generator
            result = subprocess.run([sys.executable, generator_path], check=True, capture_output=True, text=True)
            print(result.stdout)
            print("Preset data generated successfully.")
        except subprocess.CalledProcessError as err:
            print(f"Error generating presets: {err}")
            print(err.stderr)
            sys.exit(1)
    else:
        print("Preset data found. Skipping preset generation.")

def start_server():
    print("\n" + "="*60)
    print("[SATELLITE] STARTING HUMAN ACTIVITY CHANGE DETECTION SYSTEM [SATELLITE]")
    print("="*60)
    print("Portal URL: http://127.0.0.1:8000")
    print("API Documentation: http://127.0.0.1:8000/docs")
    print("="*60 + "\n")
    
    try:
        import uvicorn
        # Run server
        uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\nShutting down server. Goodbye!")
    except Exception as e:
        print(f"Failed to start server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    check_and_generate_presets()
    start_server()
