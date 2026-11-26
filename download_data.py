"""Download the original UCI Car Evaluation dataset (requires internet)."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/19/car+evaluation.zip"

def download():
    print("Downloading original Car Evaluation Dataset from UCI...")
    with urlopen(URL, timeout=30) as response:
        archive = ZipFile(BytesIO(response.read()))
    filenames = archive.namelist()
    target = next((name for name in filenames if name.endswith("car.data")), None)
    if target is None:
        raise RuntimeError(f"car.data not found in UCI ZIP: {filenames}")
    content = archive.read(target)
    (DATA_DIR / "car.data").write_bytes(content)
    print("Saved:", DATA_DIR / "car.data")

if __name__ == "__main__":
    download()
