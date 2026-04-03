"""
Download Kaggle March Machine Learning Mania 2026 data.
Requires: kaggle API key at ~/.kaggle/kaggle.json
Get it from: https://www.kaggle.com/settings -> API -> Create New Token
"""
import os
import sys
import subprocess
import zipfile

COMPETITION = "march-machine-learning-mania-2026"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def check_kaggle_auth():
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("ERROR: No Kaggle API key found.")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Click 'Create New Token' under API")
        print("3. Place the downloaded kaggle.json at ~/.kaggle/kaggle.json")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)


def download():
    check_kaggle_auth()
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Downloading data from Kaggle competition: {COMPETITION}")
    result = subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", DATA_DIR],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print("Download failed:", result.stderr)
        print("You may need to accept the competition rules at:")
        print(f"  https://www.kaggle.com/competitions/{COMPETITION}/rules")
        sys.exit(1)

    # Unzip
    for fname in os.listdir(DATA_DIR):
        if fname.endswith(".zip"):
            zip_path = os.path.join(DATA_DIR, fname)
            print(f"Extracting {fname}...")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(DATA_DIR)
            os.remove(zip_path)

    print("Data downloaded to:", DATA_DIR)
    print("Files:", os.listdir(DATA_DIR))


if __name__ == "__main__":
    download()
