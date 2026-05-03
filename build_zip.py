"""Pack the synthesized spoof attacks into a deterministic ZIP."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ATTACKS_DIR = _HERE / "spoof_attacks"
TOP_LEVEL = "rv-spoof-suite-v0.1"
ZIP_PATH = _HERE / f"{TOP_LEVEL}.zip"
LICENSE_TEXT = """Rider Vision spoof-attack test set v0.1
========================================

Source faces (7) are public-domain US Government works (17 U.S.C. § 105),
sourced from Wikimedia Commons:

  - obama.jpg     - https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg
  - biden.jpg     - https://commons.wikimedia.org/wiki/File:Joe_Biden_presidential_portrait.jpg
  - bush_w.jpg    - https://commons.wikimedia.org/wiki/File:George-W-Bush.jpeg
  - clinton.jpg   - https://commons.wikimedia.org/wiki/File:Bill_Clinton.jpg
  - reagan.jpg    - https://commons.wikimedia.org/wiki/File:Official_Portrait_of_President_Reagan_1981.jpg
  - powell.jpg    - https://commons.wikimedia.org/wiki/File:Colin_Powell_official_Secretary_of_State_photo.jpg
  - trump.jpg     - https://commons.wikimedia.org/wiki/File:Donald_Trump_official_portrait.jpg

License of source images: Public Domain (US federal-government work).

The 98 derived images in print/ and screen/ are programmatically synthesized
spoof attacks: each source face is processed through deterministic OpenCV
transforms that simulate either a printed-paper attack (perspective warp,
paper texture, shadow gradient, slight blur, low-quality JPEG re-encoding)
or a screen-replay attack (subpixel grid, moire banding, screen glare,
low-quality JPEG re-encoding). The synthesis script is open source as part
of the Rider Vision repository at IoTReady/rider_vision.

License of derived attack images: CC0 1.0 Universal (Public Domain
Dedication). Both the source images and the transforms applied are
public domain or our own work, so the derived dataset can be relicensed
as CC0 with no attribution required. Attribution to Wikimedia Commons
sources above is provided as a courtesy.

Use here: anti-spoofing model regression test for the Rider Vision
LivenessSignalProducer.
"""


def main() -> None:
    files = sorted(ATTACKS_DIR.rglob("*.jpg"))
    assert files, "no attack files"
    print(f"packing {len(files)} files into {ZIP_PATH}")

    # Deterministic zip: stable order, fixed mtime, ZIP_DEFLATED compression.
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        # LICENSE first
        info = zipfile.ZipInfo(f"{TOP_LEVEL}/LICENSE.txt", date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, LICENSE_TEXT)
        for f in files:
            rel = f.relative_to(ATTACKS_DIR)
            arcname = f"{TOP_LEVEL}/{rel.as_posix()}"
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with f.open("rb") as src:
                z.writestr(info, src.read())

    size = ZIP_PATH.stat().st_size
    h = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    print(f"size: {size} bytes ({size / 1024 / 1024:.2f} MB)")
    print(f"sha256: {h}")
    print(f"zip path: {ZIP_PATH}")


if __name__ == "__main__":
    main()
