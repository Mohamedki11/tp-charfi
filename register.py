"""Save photos of a person who agrees to appear clearly.

Usage: python register.py Sara
"""
import argparse
import os
import re
import time

import cv2

import config
from camera import open_camera
from face import FaceDetector, crop_face


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="letters, numbers, _ or - only")
    parser.add_argument("--camera", choices=["usb", "csi"],
                        default=config.CAMERA_TYPE)
    args = parser.parse_args()
    if not re.match(r"^[A-Za-z0-9_-]+$", args.name):
        parser.error("use only English letters, numbers, _ or -")

    folder = os.path.join(config.FACES_DIR, args.name)
    os.makedirs(folder, exist_ok=True)
    detector = FaceDetector()
    cap = open_camera(args.camera)
    saved = 0
    try:
        while saved < config.PHOTOS_PER_PERSON:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("The camera stopped sending images.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detect(gray)

            view = frame.copy()
            for x, y, w, h in faces:
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
            text = "SPACE: save ({}/{})  Q: quit".format(
                saved, config.PHOTOS_PER_PERSON)
            cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.imshow("Register", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            # Save only when exactly one face is visible
            if key == ord(" ") and len(faces) == 1:
                filename = "{}.png".format(int(time.time() * 1000))
                cv2.imwrite(os.path.join(folder, filename),
                            crop_face(gray, faces[0]))
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Saved {} photos in {}".format(saved, folder))


if __name__ == "__main__":
    main()
