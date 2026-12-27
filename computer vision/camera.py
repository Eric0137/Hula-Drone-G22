"""Frames from the laptop webcam or the Hula drone."""
import time
import cv2

DRONE_IP = "192.168.100.1"


def frames(source="webcam"):
    """Yield new BGR frames. Yields None while waiting, so timeouts still work."""
    if source == "webcam":
        camera = cv2.VideoCapture(0)
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.05)
                yield frame if ok else None
        finally:
            camera.release()
    elif source == "drone":
        from pyhulax import DroneAPI     # only needed for the drone
        latest = [None]

        def receive(frame):
            latest[0] = frame.image.copy()

        with DroneAPI() as drone:
            drone.connect(DRONE_IP)
            stream = drone.start_video_stream(display=False)
            stream.add_callback(receive)
            try:
                while True:
                    frame, latest[0] = latest[0], None   # never reuse a frame
                    if frame is None:
                        time.sleep(0.01)
                    yield frame
            finally:
                stream.stop()
    else:
        raise ValueError("source must be 'webcam' or 'drone'")


def center_box(frame, fraction=0.6):
    """Corners of the square in the middle of the frame where the object goes."""
    height, width = frame.shape[:2]
    side = int(min(height, width) * fraction)
    x, y = (width - side) // 2, (height - side) // 2
    return x, y, x + side, y + side


def crop_center(frame):
    x1, y1, x2, y2 = center_box(frame)
    return frame[y1:y2, x1:x2]


def show(frame, text=""):
    """Show a preview. Returns the pressed key."""
    if frame is not None:
        view = frame.copy()
        x1, y1, x2, y2 = center_box(view)
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(view, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("G22 Vision", view)
    return cv2.waitKey(1) & 0xFF
