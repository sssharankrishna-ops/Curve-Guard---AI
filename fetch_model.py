"""One-time verified official download for local vehicle inference."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

if __name__ == "__main__":
    path = Path("models/yolo11n.pt")
    digest = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
    data = path.read_bytes() if path.exists() else urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected weights. Check the official release.")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    print("Verified", path)
