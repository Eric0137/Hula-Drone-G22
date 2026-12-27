"""Collect training photos.
Usage: python collect_photos.py PLASTIC P01 session1 [webcam|drone]
Put the object inside the green box. SPACE saves, q quits.
"""
import sys
import time
from pathlib import Path
import cv2
from camera import frames, show, crop_center

if len(sys.argv) < 4 or sys.argv[1] not in ("PLASTIC", "METAL", "PAPER"):
    raise SystemExit(__doc__)
material, object_id, session = sys.argv[1:4]
if "_" in session:
    raise SystemExit("Do not use _ in the session name")
source = sys.argv[4] if len(sys.argv) > 4 else "webcam"
folder = Path(__file__).parent / "dataset" / material
folder.mkdir(parents=True, exist_ok=True)

saved = 0
for frame in frames(source):
    key = show(frame, f"{material} {object_id}: {saved} saved")
    if key == ord("q"):
        break
    if key == ord(" ") and frame is not None:
        name = f"{object_id}_{session}_{time.time_ns()}.jpg"
        if cv2.imwrite(str(folder / name), crop_center(frame)):
            saved += 1
cv2.destroyAllWindows()
