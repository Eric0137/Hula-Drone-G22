import cv2
import joblib
from material_classifier import HERE, MODEL, LABELS, features

model = joblib.load(MODEL)
for label in LABELS:
    right, scores = 0, []
    files = list((HERE / "dataset" / label).glob("*.jpg"))
    for path in files:
        p = model.predict_proba([features(cv2.imread(str(path)))])[0]
        right += model.classes_[p.argmax()] == label
        scores.append(p.max())
    print(label, f"correct {right}/{len(files)}, average confidence {sum(scores)/len(scores):.2f}")
    