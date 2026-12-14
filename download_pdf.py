"""Download the assigned Google Drive PDF into data/ (requires public link access)."""
from pathlib import Path
import gdown

FILE_ID = "13D8QjU6l7G8umY3bGet-tTmPDmaMNt_l"
DEST = Path(__file__).resolve().parent / "data" / "arthashastra_and_gita_compendium_50p.pdf"
DEST.parent.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    output = gdown.download(url, str(DEST), quiet=False)
    if not output or not DEST.exists() or DEST.stat().st_size < 10_000:
        raise SystemExit(
            "Download failed. Check that the Google Drive file is shared as "
            "'Anyone with the link - Viewer', then download it manually into data/."
        )
    print(f"Saved PDF to: {DEST}")
