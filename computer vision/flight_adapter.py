"""HULA flight adapter (pyhulax). UNTESTED ON HARDWARE: fly only with a supervisor.
Usage: python flight_adapter.py check   (no flying: battery and camera)
       python flight_adapter.py hover   (take off, hold 3 s, land)
       python flight_adapter.py leg     (take off, fly S to A, land)
Map convention: place the drone on S FACING station A.
"""
import json
import sys
import time
from pathlib import Path
from pyhulax import DroneAPI
from pyhulax.core.types import CameraPitchMode, CommandResult, VelocityLevel

DRONE_IP = "192.168.100.1"
MIN_BATTERY = 40          # percent, needed before takeoff
ABORT_BATTERY = 20        # percent, stop flying legs below this
HEIGHT_CM = 80


class FlightError(RuntimeError):
    pass


class HulaAdapter:
    def __init__(self, ip=DRONE_IP):
        self.ip, self.airborne, self.stream = ip, False, None
        self.latest = None
        self.drone = DroneAPI()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *error):
        # Runs on success, errors and Ctrl+C
        try:
            self.land_safely()
        finally:
            if self.stream:
                self.stream.stop()
            self.drone.disconnect()
        return False

    def connect(self):
        self.drone.connect(self.ip)
        self.stream = self.drone.start_video_stream(display=False)
        self.stream.add_callback(self._receive)

    def _receive(self, frame):
        self.latest = frame.image.copy()

    def battery_percent(self):
        for _ in range(30):                  # telemetry takes a moment
            try:
                return self.drone.get_battery()
            except Exception:
                time.sleep(0.1)
        raise FlightError("No battery reading")

    def frames(self):
        """New camera frames only; None while waiting."""
        while True:
            frame, self.latest = self.latest, None
            if frame is None:
                time.sleep(0.01)
            yield frame

    def capture_frame(self, timeout_s=3):
        self.latest = None                   # drop any old picture
        end = time.monotonic() + timeout_s
        for frame in self.frames():
            if frame is not None:
                return frame
            if time.monotonic() > end:
                raise FlightError("No camera frame")

    def point_camera(self, tilt_degrees):
        """0 is straight ahead, larger looks further down."""
        self.drone.set_camera_angle(CameraPitchMode.DOWN_ABSOLUTE, int(tilt_degrees))
        time.sleep(1.0)

    def _check(self, result, action):
        if result != CommandResult.SUCCESS:
            raise FlightError(f"{action} failed: {result!r}")

    def takeoff_to_approved_height(self, height_m=HEIGHT_CM / 100):
        if not 0.6 <= height_m <= 1.0:
            raise FlightError("Height must be inside the 0.6-1.0 m test band")
        battery = self.battery_percent()
        if battery < MIN_BATTERY:
            raise FlightError(f"Battery {battery}% is too low")
        self.airborne = True                 # set first, so failures still land
        self._check(self.drone.takeoff(height_cm=round(height_m * 100)), "Takeoff")
        time.sleep(2)

    def rotate(self, degrees):
        """Positive turns left, negative turns right."""
        self._check(self.drone.rotate(degrees), "Rotate")
        time.sleep(1)

    def navigate_waypoints(self, nodes, map_data):
        """Fly edge by edge along nodes, e.g. ["A", "C", "B2"].
        Positions are relative to the takeoff point, so takeoff must be at S.
        """
        points = map_data["waypoints"]
        allowed = {frozenset((e["from"], e["to"])) for e in map_data["edges"]}
        for a, b in zip(nodes, nodes[1:]):   # check everything before moving
            if frozenset((a, b)) not in allowed:
                raise FlightError(f"{a}-{b} is not a permitted edge")
        start = points["S"]
        for node in nodes[1:]:
            if self.battery_percent() < ABORT_BATTERY:
                raise FlightError("Battery low")
            right = round((points[node]["y_m"] - start["y_m"]) * 100)
            forward = round((points[node]["x_m"] - start["x_m"]) * 100)
            print(f"Flying to {node}: right {right} cm, forward {forward} cm")
            self._check(self.drone.move_to(right, forward, HEIGHT_CM,
                                           speed=VelocityLevel.SLOW), f"Move to {node}")
            time.sleep(1.5)                  # settle before the next leg

    def land_safely(self):
        if not self.airborne:
            return
        for _ in range(3):
            try:
                self._check(self.drone.land(), "Landing")
                self.airborne = False
                return
            except Exception as error:
                print("Landing problem:", error)
                time.sleep(1)
        print("LANDING NOT CONFIRMED: take manual control now")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode not in ("check", "hover", "leg"):
        raise SystemExit(__doc__)
    if mode != "check":
        if input("Supervisor present and area clear? Type FLY: ") != "FLY":
            raise SystemExit("Cancelled")
    config_path = Path(__file__).parent / "sample_config_complete.json"
    config = json.loads(config_path.read_text()) if mode == "leg" else None
    with HulaAdapter() as drone:
        print("Battery:", drone.battery_percent(), "%")
        print("Frame:", drone.capture_frame(10).shape)
        if mode == "check":
            return
        drone.takeoff_to_approved_height()
        if mode == "hover":
            time.sleep(3)
        else:
            drone.navigate_waypoints(["S", "A"], config)


if __name__ == "__main__":
    main()
