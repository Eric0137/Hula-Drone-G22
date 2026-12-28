# Vision package: material recognition (PLASTIC / METAL / PAPER)

Owner: Darren (Member 3, Python data and material recognition)

## Files you need
- `material_api.py` : the interface the mission code calls
- `material_cnn.joblib` : the trained classifier (must sit next to `material_api.py`)
- `material_cnn.py` : training script and live camera test
- `requirements.txt` : exact package versions

Do not copy `.venv`. Build your own from `requirements.txt`.

## Setup (Python 3.11 only)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```
The first run downloads the ResNet18 weights (about 45 MB), so internet is needed once.

## Quick test with a camera
```powershell
python material_cnn.py live          # camera 0
python material_cnn.py live 1        # camera 1 or a stream URL
```

## Use from the mission code
```python
from material_api import classify, classify_stable

one = classify(frame_bgr)
# {'predicted_material': 'METAL', 'confidence': 0.87, 'probabilities': {...}}

result = classify_stable(get_frame, timeout_s=10)   # get_frame() returns a BGR numpy image or None
if result['status'] == 'CONFIRMED':
    material, confidence = result['predicted_material'], result['confidence']
    # now send ONE OBJECT_PREDICTION to the server
else:
    # UNCERTAIN: rescan or reposition. Do not send a guess.
    ...
```

## Use as a separate process (JSON lines on stdin/stdout)
```powershell
python material_api.py
```
Send one line per request:
```json
{"image_path": "frame.jpg"}
```
Reply, one line:
```json
{"predicted_material": "PLASTIC", "confidence": 0.91}
```
or `{"error": "..."}`. Send `{"cmd": "quit"}` to stop.
Use this if the drone SDK needs Python 3.6 and cannot import this package directly.

## Behaviour and limits you must know
- Frames are BGR (OpenCV order). Only the **centre 60% square** is classified, matching the training crops. The object must be inside it.
- The model has **no "no object" class**. An empty table still gets a label, so a separate search/detect step must find the object first.
- `classify_stable` needs 3 consecutive frames that agree at confidence >= 0.80. The 0.80 is a **placeholder**; it must be justified from validation data in the report.
- A confirmed answer can still be wrong. Accuracy numbers are in the evidence below, not in the confidence.
- `classify_stable` has a timeout and returns `UNCERTAIN` instead of guessing.

## Evidence to include in the submission
- Training report and confusion matrix from `python material_cnn.py train dataset`
- Live test tally on objects not used in training
- Dataset manifest (objects, sessions)

## Declarations (required by the brief)
- Pretrained model: ResNet18, torchvision ImageNet weights, used as a frozen feature extractor. A scikit-learn logistic regression is trained on top.
- Generative AI assistance was used for code drafting and debugging.
- Libraries: OpenCV, NumPy, scikit-learn, joblib, PyTorch, torchvision, Pillow.

## Never commit or send
Group tokens, passwords, or the practice server database.
