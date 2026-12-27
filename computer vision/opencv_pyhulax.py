"""Group 22: Hula camera with OpenCV.
Run:  python opencv_pyhulax.py
Keys: 1 original, 2 grayscale, 3 blur, 4 edges, q quit
"""
import time
import cv2
from pyhulax import DroneAPI

DRONE_IP = "192.168.100.1"
latest_frame = None                      # newest camera picture


def receive_frame(frame):
    """Called by the video stream for every new frame."""
    global latest_frame
    latest_frame = frame.image.copy()


def process(frame, mode):
    """Return the frame processed according to the chosen mode."""
    if mode == "1":
        return frame.copy()
    if mode == "3":
        return cv2.GaussianBlur(frame, (15, 15), 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == "4":
        gray = cv2.Canny(gray, 100, 200)             # edge detection
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)    # back to 3 channels


def draw_center(image):
    """Draw crosshairs through the middle of the picture."""
    height, width = image.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.line(image, (cx, 0), (cx, height), (0, 255, 0), 1)
    cv2.line(image, (0, cy), (width, cy), (0, 255, 0), 1)
    cv2.circle(image, (cx, cy), 6, (0, 0, 255), -1)


def main():
    mode = "1"
    with DroneAPI() as drone:
        drone.connect(DRONE_IP)
        stream = drone.start_video_stream(display=False)
        stream.add_callback(receive_frame)
        try:
            while True:
                if latest_frame is None:             # nothing received yet
                    time.sleep(0.01)
                    continue
                frame = latest_frame.copy()
                output = process(frame, mode)
                draw_center(output)
                # Original on the left, processed on the right
                cv2.imshow("G22 OpenCV", cv2.hconcat([frame, output]))

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    mode = chr(key)
        finally:
            stream.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
