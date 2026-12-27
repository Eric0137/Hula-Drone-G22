"""Train and use the material classifier.
Usage: python material_classifier.py train
       python material_classifier.py predict [webcam|drone]
"""
import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from camera import frames, show, crop_center

HERE = Path(__file__).parent
MODEL = HERE / "material_model.joblib"
LABELS = ["PLASTIC", "METAL", "PAPER"]


def features(image):
    """Colour histograms plus shape/texture (HOG), as in the practice kit."""
    image = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hists = [cv2.calcHist([hsv], [c], None, [32], [0, 256]).ravel() for c in range(3)]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (8, 8), 9).compute(gray).ravel()
    return np.concatenate([*(h / (h.sum() + 1e-6) for h in hists), hog]).astype("float32")


def train(root=HERE / "dataset"):
    X, y, sessions = [], [], []
    for label in LABELS:
        files = sorted((root / label).glob("*.jpg"))
        if len(files) < 8:
            raise SystemExit(f"Need at least 8 photos for {label}")
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise SystemExit(f"Cannot read {path}")
            X.append(features(image))
            y.append(label)
            sessions.append(path.stem.split("_")[1])
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    for label in LABELS:
        if len({s for s, l in zip(sessions, y) if l == label}) < 2:
            raise SystemExit(f"{label} needs photos from at least 2 sessions")
    # Each session is tested by a model that never saw it
    predicted = cross_val_predict(model, np.array(X), np.array(y),
                                  groups=sessions, cv=LeaveOneGroupOut())
    print(classification_report(y, predicted, zero_division=0))
    print("Confusion matrix", LABELS)
    print(confusion_matrix(y, predicted, labels=LABELS))
    joblib.dump(model.fit(np.array(X), np.array(y)), MODEL)
    print("Saved", MODEL)


def classify(source_frames, needed=10, threshold=0.7, timeout_s=20, preview=True):
    """Average several frames. Returns (material or None, confidence)."""
    model = joblib.load(MODEL)
    recent, confidence, end = [], 0.0, time.monotonic() + timeout_s
    for frame in source_frames:
        if frame is not None:
            probabilities = model.predict_proba([features(crop_center(frame))])[0]
            recent = (recent + [probabilities])[-needed:]
            mean = np.mean(recent, axis=0)
            confidence = float(mean.max())
            if len(recent) == needed and confidence >= threshold:
                return str(model.classes_[mean.argmax()]), confidence
        if preview and show(frame, f"confidence {confidence:.2f}") == ord("q"):
            break
        if time.monotonic() > end:
            break
    return None, confidence            # not sure: do not send a prediction


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train()
    elif sys.argv[1:2] == ["predict"]:
        source = sys.argv[2] if len(sys.argv) > 2 else "webcam"
        print(classify(frames(source)))
        cv2.destroyAllWindows()
    else:
        raise SystemExit(__doc__)
