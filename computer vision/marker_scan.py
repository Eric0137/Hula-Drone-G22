"""Station marker scanning and arrival verification.
Usage: python marker_scan.py S|B1|B2|B3 [webcam|drone] [config.json]
"""
import json
import sys
import time
import cv2
from camera import frames, show

# Practice defaults only. The mission must pass in the config from the server.
MARKERS = {"S": 0, "B1": 10, "B2": 11, "B3": 12}
DICTIONARY = "DICT_4X4_50"
_detectors = {}


def read_ids(frame, dictionary=DICTIONARY):
    if dictionary not in _detectors:
        _detectors[dictionary] = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
            cv2.aruco.DetectorParameters())
    ids = _detectors[dictionary].detectMarkers(frame)[1]
    return [] if ids is None else [int(i) for i in ids.flatten()]


def _scan(source_frames, wanted, dictionary, timeout_s, required, preview):
    """Return the first wanted ID seen `required` frames in a row, else None."""
    counts, end = {}, time.monotonic() + timeout_s
    for frame in source_frames:
        if frame is not None:
            seen = set(read_ids(frame, dictionary)) & set(wanted)
            counts = {i: counts.get(i, 0) + 1 for i in seen}
            confirmed = [i for i, n in counts.items() if n >= required]
            if confirmed:
                # Two stations confirmed at once is ambiguous: keep looking
                if len(confirmed) == 1:
                    return confirmed[0]
        if preview and show(frame, "Scanning marker...") == ord("q"):
            break
        if time.monotonic() > end:
            break
    return None


def scan_marker(source_frames, marker_id, timeout_s=20, required=3,
                preview=True, dictionary=DICTIONARY):
    """True if this exact marker is confirmed before the timeout."""
    return _scan(source_frames, [marker_id], dictionary,
                 timeout_s, required, preview) is not None


def verify_arrival(source_frames, config, timeout_s=20, required=3, preview=True):
    """Return (station, marker_id) actually SEEN by the camera, or (None, None).
    Send only this observed ID to the server, never the one you expected.
    """
    names = {number: station for station, number in config["station_markers"].items()}
    seen = _scan(source_frames, names, config["marker_dictionary"],
                 timeout_s, required, preview)
    return (names[seen], seen) if seen is not None else (None, None)


if __name__ == "__main__":
    station = sys.argv[1] if len(sys.argv) > 1 else "S"
    source = sys.argv[2] if len(sys.argv) > 2 else "webcam"
    config = {"station_markers": MARKERS, "marker_dictionary": DICTIONARY}
    if len(sys.argv) > 3:
        with open(sys.argv[3], encoding="utf-8") as file:
            config = json.load(file)
    found = verify_arrival(frames(source), config)
    print("Seen:", found, "| expected:", station,
          "->", "MATCH" if found[0] == station else "NO MATCH")
    cv2.destroyAllWindows()
