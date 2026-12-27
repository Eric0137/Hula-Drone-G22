"""Pick a picture, get it back with the material label.
Usage: python label_image.py            (opens a file picker)
       python label_image.py photo.jpg
The object should fill most of the picture.
"""
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
from material_classifier import HERE, MODEL, features

THRESHOLD = 0.7


def pick_file():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choose a picture", filetypes=[("Pictures", "*.jpg *.jpeg *.png *.bmp")])
    root.destroy()
    return path


def label_image(image, model):
    """Return a copy of the image with the label written above it, and the label."""
    probabilities = model.predict_proba([features(image)])[0]
    best = str(model.classes_[probabilities.argmax()])
    score = probabilities.max()
    text = f"{best} {score:.2f}" if score >= THRESHOLD else f"NOT SURE ({best}? {score:.2f})"
    width = 640
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    view = cv2.resize(image, (width, height))
    view = cv2.copyMakeBorder(view, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    return view, text


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else pick_file()
    if not path:
        raise SystemExit("No picture chosen.")
    if not MODEL.exists():
        raise SystemExit("Train the model first.")
    # fromfile + imdecode also works with unusual characters in Windows paths
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("Cannot read that picture. Use JPG or PNG.")
    view, text = label_image(image, joblib.load(MODEL))
    print(text)

    output = HERE / "labelled" / f"{Path(path).stem}_labelled.jpg"
    output.parent.mkdir(exist_ok=True)
    cv2.imencode(".jpg", view)[1].tofile(str(output))
    print("Saved", output)

    # Shrink tall photos so they fit on the screen
    scale = min(1.0, 800 / view.shape[0])
    cv2.imshow("Result (press any key to close)", cv2.resize(view, None, fx=scale, fy=scale))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    