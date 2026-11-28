"""Privacy camera: only registered faces appear clearly.

Usage: python main.py            (laptop or USB camera)
       python main.py --camera csi   (Jetson Nano ribbon camera)
"""
import argparse
import time

import cv2

import config
from camera import open_camera
from face import FaceDetector, Recognizer, crop_face

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)


def pixelate(frame, box):
    """Hide a region by shrinking it a lot, then enlarging it again."""
    x, y, w, h = box
    # Add a margin so hair, chin and ears are hidden too
    mx, my = w // 5, h // 4
    x1, y1 = max(x - mx, 0), max(y - my, 0)
    x2 = min(x + w + mx, frame.shape[1])
    y2 = min(y + h + my, frame.shape[0])
    region = frame[y1:y2, x1:x2]
    small = cv2.resize(region, (8, 8), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1),
                                     interpolation=cv2.INTER_NEAREST)


def overlaps(a, b):
    return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and
            a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


def process(frame, detector, recognizer, threshold, held):
    """Blur unknown faces. 'held' remembers recent unknown boxes."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    known, unknown = [], []
    for box in detector.detect(gray):
        name, dist = recognizer.identify(crop_face(gray, box), threshold)
        if name is None:
            unknown.append((box, dist))
        else:
            known.append((box, name, dist))

    # Age the remembered boxes and drop the ones now replaced by a detection
    visible = [item[0] for item in unknown] + [item[0] for item in known]
    held[:] = [(box, left - 1) for box, left in held
               if left > 1 and not any(overlaps(box, v) for v in visible)]
    held.extend((box, config.HOLD_FRAMES) for box, _ in unknown)

    for box, _ in held:
        pixelate(frame, box)

    for (x, y, w, h), dist in unknown:
        cv2.putText(frame, "Unknown {:.2f}".format(dist), (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
    for (x, y, w, h), name, dist in known:
        cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
        cv2.putText(frame, "{} {:.2f}".format(name, dist), (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", choices=["usb", "csi"],
                        default=config.CAMERA_TYPE)
    args = parser.parse_args()

    detector = FaceDetector()
    recognizer = Recognizer()
    recognizer.load()
    print("Loaded {} saved photos".format(len(recognizer.known)))

    cap = open_camera(args.camera)
    threshold = config.THRESHOLD
    held = []
    previous = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("The camera stopped sending images.")
            frame = process(frame, detector, recognizer, threshold, held)

            now = time.time()
            fps = 1.0 / max(now - previous, 1e-6)
            previous = now
            text = "FPS {:.0f}  Threshold {:.2f}  (+/-, Q)".format(fps, threshold)
            cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, YELLOW, 2)
            cv2.imshow("Privacy camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("+"), ord("=")):
                threshold = min(threshold + 0.01, 1.0)
            if key == ord("-"):
                threshold = max(threshold - 0.01, 0.0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
