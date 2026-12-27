"""Live Hula drone camera with Gemini material answers.
Needs the drone's Wi-Fi AND a second internet connection.
Keys: SPACE ask once, a auto ask on/off, q quit
This only reads the camera. It does not fly the drone.
"""
from gemini_laptop import run

if __name__ == "__main__":
    run("drone")
