"""Search the table from a safe viewing point and name the material.
Usage: python table_search.py          (drone on a stand or table, no flying)
       python table_search.py fly      (hover and search, then land)
Needs GEMINI_API_KEY and internet.
"""
import os
import sys
import time
import cv2
from google import genai
from google.genai import types
from camera import crop_center, show
from flight_adapter import HulaAdapter

TILTS = [15, 30, 45]           # camera degrees downward
YAWS = [0, -25, 25]            # body turn from the starting heading
REQUIRED = 3                   # agreeing answers in a row
PROMPT = ("Is there a food container, jar, tin or tray in this image? "
          "Answer its material PLASTIC, METAL or PAPER, or NONE if there is none.")
SCHEMA = {"type": "string", "enum": ["PLASTIC", "METAL", "PAPER", "NONE"]}


def gemini_classifier():
    client = genai.Client()
    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

    def classify(image):
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        response = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="text/x.enum", response_schema=SCHEMA))
        return response.text.strip()

    return classify


def look(drone, classify, end):
    """Material if REQUIRED fresh frames agree, else None."""
    first = None
    for _ in range(REQUIRED):
        if time.monotonic() > end:
            return None
        frame = drone.capture_frame()
        show(frame, "Searching...")
        answer = classify(crop_center(frame))
        print("  saw:", answer)
        if answer == "NONE" or (first and answer != first):
            return None
        first = answer
    return first


def search_table(drone, classify, timeout_s=90):
    """Sweep camera tilt (and heading, if airborne).
    Returns a dict with material, tilt and yaw, or None if nothing was found.
    """
    end, heading = time.monotonic() + timeout_s, 0
    yaws = YAWS if drone.airborne else [0]
    try:
        for yaw in yaws:
            if yaw != heading:
                drone.rotate(heading - yaw)      # positive yaw means right
                heading = yaw
            for tilt in TILTS:
                if time.monotonic() > end:
                    return None
                drone.point_camera(tilt)
                print(f"Looking: yaw {yaw}, tilt {tilt}")
                try:
                    material = look(drone, classify, end)
                except Exception as error:       # camera or network problem
                    print("  retrying elsewhere:", error)
                    continue
                if material:
                    return {"material": material, "yaw": yaw, "tilt": tilt}
        return None
    finally:
        if heading:
            drone.rotate(heading)                # face the starting direction
        drone.point_camera(0)


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY first.")
    fly = sys.argv[1:] == ["fly"]
    if fly and input("Supervisor present and area clear? Type FLY: ") != "FLY":
        raise SystemExit("Cancelled")
    classify = gemini_classifier()
    with HulaAdapter() as drone:
        drone.capture_frame(10)
        if fly:
            drone.takeoff_to_approved_height()
        print("Result:", search_table(drone, classify) or "NOTHING FOUND")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
