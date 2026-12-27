"""Scan a station marker.  Usage: python marker_scan.py S|B1|B2|B3 [webcam|drone]"""
import sys
import time
import cv2
from camera import frames, show

# Practice defaults. In the mission, use station_markers from the server config.
MARKERS = {"S": 0, "B1": 10, "B2": 11, "B3": 12}
DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters())


def read_ids(frame):
    ids = DETECTOR.detectMarkers(frame)[1]
    return [] if ids is None else [int(i) for i in ids.flatten()]


def scan_marker(source_frames, marker_id, timeout_s=20, required=3, preview=True):
    """True after `required` frames in a row show the marker, else False."""
    count, end = 0, time.monotonic() + timeout_s
    for frame in source_frames:
        if frame is not None:
            count = count + 1 if marker_id in read_ids(frame) else 0
        if count >= required:
            return True
        if preview and show(frame, f"Marker {marker_id}: {count}/{required}") == ord("q"):
            break
        if time.monotonic() > end:
            break
    return False


if __name__ == "__main__":
    station = sys.argv[1] if len(sys.argv) > 1 else "S"
    source = sys.argv[2] if len(sys.argv) > 2 else "webcam"
    found = scan_marker(frames(source), MARKERS[station])
    print(station, "CONFIRMED" if found else "NOT FOUND")
    cv2.destroyAllWindows()
