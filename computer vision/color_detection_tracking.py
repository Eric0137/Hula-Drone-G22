"""Group 22: colour detection and object tracking.
Run:  python color_detection_tracking.py
Keys: r red, g green, b blue, q quit
This only SHOWS which way to move. It does not fly the drone.
"""
import time
import cv2
import numpy as np
from pyhulax import DroneAPI

DRONE_IP = "192.168.100.1"
THRESHOLD = 40        # pixels from centre that still count as centred
MIN_AREA = 500        # ignore blobs smaller than this (noise)

# HSV ranges (lowest, highest). Tune these for your room lighting.
# Red sits at both ends of the hue scale, so it needs two ranges.
COLOURS = {
    "red":   [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    "green": [((35, 60, 60), (85, 255, 255))],
    "blue":  [((90, 80, 50), (130, 255, 255))],
}
latest_frame = None


def receive_frame(frame):
    """Called by the video stream for every new frame."""
    global latest_frame
    latest_frame = frame.image.copy()


def make_mask(frame, colour):
    """White where the chosen colour is, black elsewhere."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def find_object(mask):
    """Return (x, y, w, h) of the largest blob, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_AREA:
        return None
    return cv2.boundingRect(largest)


def direction(offset, negative, positive):
    """Turn a pixel offset into an instruction."""
    if abs(offset) < THRESHOLD:
        return "CENTER"
    return positive if offset > 0 else negative


def track(frame, box, colour):
    """Draw the result on the frame and return the instruction text."""
    height, width = frame.shape[:2]
    centre = (width // 2, height // 2)
    cv2.circle(frame, centre, 6, (255, 0, 0), -1)
    text = f"{colour}: NOT FOUND"
    if box is not None:
        x, y, w, h = box
        target = (x + w // 2, y + h // 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(frame, target, 6, (0, 0, 255), -1)
        cv2.line(frame, centre, target, (0, 255, 255), 2)
        horizontal = direction(target[0] - centre[0], "MOVE LEFT", "MOVE RIGHT")
        vertical = direction(target[1] - centre[1], "MOVE UP", "MOVE DOWN")
        text = f"{colour}: {horizontal} / {vertical}"
    cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return text


def main():
    colour = "green"
    keys = {ord("r"): "red", ord("g"): "green", ord("b"): "blue"}
    with DroneAPI() as drone:
        drone.connect(DRONE_IP)
        stream = drone.start_video_stream(display=False)
        stream.add_callback(receive_frame)
        try:
            while True:
                if latest_frame is None:
                    time.sleep(0.01)
                    continue
                frame = latest_frame.copy()
                mask = make_mask(frame, colour)
                track(frame, find_object(mask), colour)
                cv2.imshow("G22 Tracking", frame)
                cv2.imshow("G22 Mask", mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                colour = keys.get(key, colour)
        finally:
            stream.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
