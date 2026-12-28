"""Live laptop camera: station markers and Gemini material answers.
Markers work automatically and offline. Gemini needs internet.
Keys: SPACE ask once, a auto ask on/off, q quit
"""
import os
import threading
import time
from pathlib import Path
import cv2
from google import genai
from camera import frames, show, crop_center
from gemini_material import ask_gemini
from marker_scan import MARKERS, read_ids

AUTO_SECONDS = 10     # time between automatic requests (watch your quota)


FOLDER = Path(__file__).parent / "detections"


def save_labelled(image, label, source):
    """Save the image with the label written above it."""
    view = cv2.resize(image, (640, image.shape[0] * 640 // image.shape[1]))
    view = cv2.copyMakeBorder(view, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(view, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    FOLDER.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 10**9 // 10**6:03d}"
    path = FOLDER / f"{label}_{source}_{stamp}.jpg"
    cv2.imencode(".jpg", view)[1].tofile(str(path))
    return path


def run(source="webcam"):
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY first.")
    client = genai.Client()
    state = {"text": "SPACE: ask  a: auto  q: quit", "busy": False}
    auto, last_sent, latest = False, 0.0, None
    names = {number: station for station, number in MARKERS.items()}
    last_id, count, station = None, 0, ""
    saved_at = {}      # when each station was last saved

    def worker(image):
        """Runs in the background so the video does not freeze."""
        start = time.monotonic()
        try:
            answer = ask_gemini(client, image)
            state["text"] = answer
            print(f"{answer} ({time.monotonic() - start:.1f} s)")
            try:
                print("Saved", save_labelled(image, answer, source))
            except OSError as error:
                print("Could not save the image:", error)
        except Exception as error:
            state["text"] = "ERROR (see terminal)"
            print("Gemini request failed:", error)
        finally:
            state["busy"] = False

    for frame in frames(source):
        if frame is not None:
            latest = frame
            # A station must be seen 3 frames in a row to be confirmed
            seen = next((i for i in read_ids(frame) if i in names), None)
            count = 0 if seen is None else count + 1 if seen == last_id else 1
            last_id = seen
            if count == 3:
                print(f"Station {names[seen]} confirmed (marker {seen})")
                # Whole frame, as the marker can be anywhere. 5 s gap stops duplicates.
                if time.monotonic() - saved_at.get(seen, float("-inf")) >= 5:
                    try:
                        print("Saved", save_labelled(frame, f"Station-{names[seen]}", source))
                        saved_at[seen] = time.monotonic()
                    except OSError as error:
                        print("Could not save the image:", error)
            station = f"Station {names[seen]}" if count >= 3 else ""
        label = state["text"] + (" ...processing" if state["busy"] else "")
        # While a station is confirmed, show only the station
        key = show(frame, station or label + (" [AUTO]" if auto else ""))
        if key == ord("q"):
            break
        if key == ord("a"):
            auto = not auto
        due = auto and time.monotonic() - last_sent >= AUTO_SECONDS
        if (key == ord(" ") or due) and latest is not None and not state["busy"]:
            state["busy"], last_sent = True, time.monotonic()
            image = crop_center(latest).copy()
            threading.Thread(target=worker, args=(image,), daemon=True).start()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run("webcam")
