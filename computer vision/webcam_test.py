"""Test the new vision code with the laptop webcam.  Press q to quit."""
import cv2
import joblib
import numpy as np
from camera import frames, show, crop_center
from marker_scan import MARKERS, read_ids
from material_classifier import MODEL, features


def main():
    model = joblib.load(MODEL) if MODEL.exists() else None
    if model is None:
        print("No trained model yet: testing markers only.")
    names = {number: station for station, number in MARKERS.items()}
    last_id, count, recent = None, 0, []

    for frame in frames("webcam"):
        text = "Waiting for webcam..."
        if frame is not None:
            # Marker: the same station must be seen 3 frames in a row
            seen = next((i for i in read_ids(frame) if i in names), None)
            count = 0 if seen is None else count + 1 if seen == last_id else 1
            last_id = seen
            if count >= 3:
                text = f"Station {names[seen]} CONFIRMED"
                recent = []
            elif model is None:
                text = "Show a station marker"
            else:
                # Material: average the last 10 frames
                probabilities = model.predict_proba([features(crop_center(frame))])[0]
                recent = (recent + [probabilities])[-10:]
                mean = np.mean(recent, axis=0)
                label = model.classes_[mean.argmax()] if mean.max() >= 0.7 else "NOT SURE"
                text = f"{label} ({mean.max():.2f})"
        if show(frame, text) == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
