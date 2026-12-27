import cv2
import color_detection_tracking as t   # your group's tracking code

camera = cv2.VideoCapture(0)           # 0 = laptop webcam
colour = "green"
keys = {ord("r"): "red", ord("g"): "green", ord("b"): "blue"}

while True:
    ok, frame = camera.read()
    if not ok:
        print("Cannot read the webcam")
        break

    mask = t.make_mask(frame, colour)
    t.track(frame, t.find_object(mask), colour)
    cv2.imshow("Tracking", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    colour = keys.get(key, colour)

camera.release()
cv2.destroyAllWindows()