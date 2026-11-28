"""All the settings in one place."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "data", "faces")

# Camera
CAMERA_TYPE = "usb"      # "usb" (also the laptop webcam) or "csi" (Nano ribbon camera)
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Face detection
MIN_FACE_SIZE = 80       # ignore faces smaller than this (pixels)

# Recognition
FACE_SIZE = 128          # every face is resized to FACE_SIZE x FACE_SIZE
GRID = 8                 # the face is split into GRID x GRID cells
THRESHOLD = 0.25         # distance above this = Unknown. Tune it with + and -

# Privacy
HOLD_FRAMES = 10         # keep blurring for a few frames if detection drops
PHOTOS_PER_PERSON = 20
