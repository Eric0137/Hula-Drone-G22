"""Ask Gemini what material an object is made of. Needs internet.
Usage: python gemini_material.py            (opens a file picker)
       python gemini_material.py photo.jpg
       python gemini_material.py webcam     (SPACE to capture, q to quit)
Set your API key first in the GEMINI_API_KEY environment variable.
"""
import os
import sys
import cv2
import numpy as np
from google import genai
from google.genai import types
from camera import frames, show, crop_center
from label_image import pick_file

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
PROMPT = "Material of the held object? Reply with one word: PLASTIC, METAL or PAPER."
SCHEMA = {"type": "string", "enum": ["PLASTIC", "METAL", "PAPER"]}


def ask_gemini(client, image):
    """Send one image and return PLASTIC, METAL or PAPER."""
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="text/x.enum", response_schema=SCHEMA),
    )
    return response.text.strip()


def capture():
    """Return the inside of the green box when SPACE is pressed."""
    for frame in frames("webcam"):
        key = show(frame, "SPACE: ask Gemini")
        if key == ord("q"):
            return None
        if key == ord(" ") and frame is not None:
            return crop_center(frame)


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY first.")
    source = sys.argv[1] if len(sys.argv) > 1 else pick_file()
    if not source:
        raise SystemExit("No picture chosen.")
    if source == "webcam":
        image = capture()
        cv2.destroyAllWindows()
    else:
        image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("No image to send.")

    print("Asking Gemini...")
    try:
        answer = ask_gemini(genai.Client(), image)
    except Exception as error:
        raise SystemExit(f"Gemini request failed: {error}")
    print(answer)


if __name__ == "__main__":
    main()
