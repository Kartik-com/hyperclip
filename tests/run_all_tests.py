import subprocess
import sys
import time
from pathlib import Path
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXE = ROOT_DIR / ".venv" / "Scripts" / "python.exe"

def main():
    print("Starting HyperClip Studio server for testing...")
    server = subprocess.Popen(
        [str(PYTHON_EXE), "studio.py"],
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    try:
        started = False
        for attempt in range(40):
            if server.poll() is not None:
                print(f"Server exited early with code {server.returncode}!")
                sys.exit(1)

            try:
                res = httpx.get("http://127.0.0.1:8484/api/status", timeout=1.0)
                if res.status_code == 200:
                    print(f"Connected to server on attempt {attempt+1}!")
                    started = True
                    break
            except Exception:
                time.sleep(0.5)

        if not started:
            print("ERROR: Server failed to respond on port 8484.")
            sys.exit(1)

        suites = [
            "tests/test_provider_routing.py",
            "tests/test_tracking_layout.py",
            "tests/test_api_integration.py",
            "tests/test_studio_e2e.py"
        ]

        for suite in suites:
            print(f"\n=======================================================")
            print(f"  EXECUTING SUITE: {suite}")
            print(f"=======================================================")
            res = subprocess.run(
                [str(PYTHON_EXE), "-m", "pytest", suite, "-v"],
                cwd=str(ROOT_DIR)
            )
            if res.returncode != 0:
                print(f"\nFAILED: {suite} exited with code {res.returncode}")
                sys.exit(res.returncode)
            print(f"PASSED: {suite}")

        print("\n🎉 ALL TEST SUITES PASSED SUCCESSFULLY!")
        sys.exit(0)
    finally:
        print("Stopping server...")
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()

if __name__ == "__main__":
    main()
