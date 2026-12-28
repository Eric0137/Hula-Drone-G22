"""Material classifier using a pretrained ResNet18 as the feature extractor.

Install once (in the .venv):   python -m pip install torch torchvision
Train:   python material_cnn.py train dataset
Live:    python material_cnn.py live            (camera 0)
         python material_cnn.py live 1          (camera 1, or a stream URL)
Keys in live mode: q = quit

Uses the same dataset/PLASTIC, dataset/METAL, dataset/PAPER folders as before.
The first run downloads the ResNet18 weights (about 45 MB), so it needs internet once.
"""
import sys, pathlib, collections
import cv2, joblib, numpy as np
import torch
from PIL import Image
from torchvision import models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

LABELS = ['PLASTIC', 'METAL', 'PAPER']
MODEL_FILE = 'material_cnn.joblib'
THRESHOLD = 0.80   # placeholder: choose from validation data later
AGREE = 3          # consecutive confident frames needed to confirm

_weights = models.ResNet18_Weights.DEFAULT
_net = models.resnet18(weights=_weights)
_net.fc = torch.nn.Identity()   # drop the ImageNet classifier, keep the 512-number embedding
_net.eval()
_prep = _weights.transforms()


def embed(bgr):
    """BGR image (OpenCV) -> 512-number feature vector."""
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        return _net(_prep(img).unsqueeze(0))[0].numpy()


def train(root):
    root = pathlib.Path(root)
    X, y = [], []
    for label in LABELS:
        files = [p for p in (root / label).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        print(f'{label}: {len(files)} images')
        for p in files:
            im = cv2.imread(str(p))
            if im is None:
                print('  skipped unreadable:', p.name)
                continue
            X.append(embed(im))
            y.append(label)
    if len(set(y)) < 3:
        raise SystemExit('Need images in all three folders.')
    X, y = np.array(X), np.array(y)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=3000, class_weight='balanced')
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(classification_report(yte, pred, labels=LABELS, zero_division=0))
    print('Confusion matrix (rows = true, cols = predicted), order:', LABELS)
    print(confusion_matrix(yte, pred, labels=LABELS))
    print('NOTE: random split. Near-duplicate photos can sit on both sides, so treat this as optimistic.'
          ' The live test on unseen objects is the real check.')

    clf.fit(X, y)   # refit on everything for the saved model
    joblib.dump(clf, MODEL_FILE)
    print('Model saved:', MODEL_FILE)


def live(source):
    clf = joblib.load(MODEL_FILE)
    cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if source.isdigit() else cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open camera source: {source}')
    history = collections.deque(maxlen=AGREE)
    last = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print('No frame received.')
            break
        h, w = frame.shape[:2]
        side = int(min(h, w) * 0.6)
        x0, y0 = (w - side) // 2, (h - side) // 2
        crop = frame[y0:y0 + side, x0:x0 + side]

        probs = clf.predict_proba(embed(crop).reshape(1, -1))[0]
        i = int(np.argmax(probs))
        label, conf = str(clf.classes_[i]), float(probs[i])

        history.append(label if conf >= THRESHOLD else None)
        confirmed = None
        if len(history) == AGREE and history[0] is not None and history.count(history[0]) == AGREE:
            confirmed = history[0]
        if confirmed and confirmed != last:
            print(f'CONFIRMED: {confirmed} (confidence {conf:.2f})')
        if confirmed:
            last = confirmed

        cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), (0, 200, 0), 2)
        cv2.putText(frame, f'live: {label} {conf:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        status = f'CONFIRMED: {confirmed}' if confirmed else 'uncertain - keep scanning'
        cv2.putText(frame, status, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 200, 0) if confirmed else (0, 165, 255), 2)
        cv2.imshow('HULA material (q = quit)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == 'train':
        train(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == 'live':
        live(sys.argv[2] if len(sys.argv) > 2 else '0')
    else:
        raise SystemExit('Usage: material_cnn.py train dataset   OR   material_cnn.py live [camera]')