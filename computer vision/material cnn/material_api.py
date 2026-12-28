"""Material recognition API for the mission code (Python 3.11 side).

Three ways to use it:

1) Import it:
       from material_api import classify, classify_stable
       result = classify(frame_bgr)
       # {'predicted_material': 'PLASTIC', 'confidence': 0.91, 'probabilities': {...}}

2) Stable scan with a rescan policy (use this at Station A):
       result = classify_stable(get_frame)      # get_frame() returns a BGR numpy image, or None
       # {'status': 'CONFIRMED', 'predicted_material': 'PLASTIC', 'confidence': 0.88, 'frames_used': 7}
       # or {'status': 'UNCERTAIN', ...}  -> do NOT send OBJECT_PREDICTION; rescan or reposition

3) As a separate process speaking JSON lines on stdin/stdout (for a Python 3.6 drone process or the C++ side):
       python material_api.py
       -> send:    {"image_path": "frame.jpg"}
       <- receive: {"predicted_material": "PLASTIC", "confidence": 0.91}
       -> send:    {"cmd": "quit"}

Needs material_cnn.joblib in the same folder as this file.
"""
import sys, json, time, pathlib, collections
import numpy as np

MODEL_FILE = pathlib.Path(__file__).with_name('material_cnn.joblib')
THRESHOLD = 0.80   # PLACEHOLDER: justify from validation data in the report
AGREE = 3          # consecutive confident frames that must agree
CROP_FRACTION = 0.6  # centre square, same as the live test and the training crops

_state = {}


def _load():
    """Load the network and the classifier once, on first use."""
    if not _state:
        import joblib, torch
        from PIL import Image
        from torchvision import models
        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        net.eval()
        _state.update(clf=joblib.load(MODEL_FILE), net=net, prep=weights.transforms(),
                      torch=torch, Image=Image)
    return _state


def _centre_crop(frame_bgr):
    h, w = frame_bgr.shape[:2]
    side = int(min(h, w) * CROP_FRACTION)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return frame_bgr[y0:y0 + side, x0:x0 + side]


def classify(frame_bgr, centre_crop=True):
    """One BGR image (OpenCV style) -> prediction dict. Never raises on low confidence."""
    s = _load()
    img = _centre_crop(frame_bgr) if centre_crop else frame_bgr
    rgb = np.ascontiguousarray(img[:, :, ::-1])   # BGR -> RGB
    with s['torch'].no_grad():
        vec = s['net'](s['prep'](s['Image'].fromarray(rgb)).unsqueeze(0))[0].numpy()
    probs = s['clf'].predict_proba(vec.reshape(1, -1))[0]
    i = int(np.argmax(probs))
    return {
        'predicted_material': str(s['clf'].classes_[i]),
        'confidence': round(float(probs[i]), 4),
        'probabilities': {str(c): round(float(p), 4) for c, p in zip(s['clf'].classes_, probs)},
    }


def classify_stable(get_frame, threshold=THRESHOLD, agree=AGREE, timeout_s=10.0):
    """Keep scanning until `agree` consecutive frames give the same material at >= threshold.

    Low-confidence or missing frames break the streak (no forced guess).
    On timeout returns status UNCERTAIN so the caller can reposition / rescan or stop safely.
    """
    deadline = time.monotonic() + timeout_s
    streak = collections.deque(maxlen=agree)
    confs = collections.deque(maxlen=agree)
    used, last = 0, None
    while time.monotonic() < deadline:
        frame = get_frame()
        if frame is None:
            streak.clear(); confs.clear()
            time.sleep(0.05)
            continue
        last = classify(frame)
        used += 1
        if last['confidence'] >= threshold:
            streak.append(last['predicted_material']); confs.append(last['confidence'])
        else:
            streak.clear(); confs.clear()
        if len(streak) == agree and len(set(streak)) == 1:
            return {'status': 'CONFIRMED', 'predicted_material': streak[0],
                    'confidence': round(float(np.mean(confs)), 4), 'frames_used': used}
    out = {'status': 'UNCERTAIN', 'frames_used': used}
    if last:
        out.update(last_material=last['predicted_material'], last_confidence=last['confidence'])
    return out


def _serve():
    """JSON lines on stdin -> JSON lines on stdout."""
    import cv2
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if msg.get('cmd') == 'quit':
                break
            frame = cv2.imread(msg['image_path'])
            if frame is None:
                raise ValueError('cannot read image: ' + str(msg['image_path']))
            r = classify(frame)
            reply = {'predicted_material': r['predicted_material'], 'confidence': r['confidence']}
        except Exception as e:
            reply = {'error': str(e)}
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    _serve()
