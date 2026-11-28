"""Face detection (OpenCV) and face recognition (LBPH written with loops)."""
import os

import cv2

import config

CASCADE_NAME = "haarcascade_frontalface_default.xml"


def find_cascade():
    """The detector file lives in different places on a laptop and on the Nano."""
    folders = [config.BASE_DIR]
    if hasattr(cv2, "data"):
        folders.append(cv2.data.haarcascades)
    folders += ["/usr/share/opencv4/haarcascades",
                "/usr/share/opencv/haarcascades"]
    for folder in folders:
        path = os.path.join(folder, CASCADE_NAME)
        if os.path.isfile(path):
            return path
    raise RuntimeError("Cannot find " + CASCADE_NAME +
                       ". Copy it into the project folder.")


class FaceDetector:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(find_cascade())
        if self.cascade.empty():
            raise RuntimeError("The face detector file could not be loaded.")

    def detect(self, gray):
        """Return a list of (x, y, w, h) boxes."""
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(config.MIN_FACE_SIZE, config.MIN_FACE_SIZE))
        return [tuple(int(v) for v in box) for box in faces]


def crop_face(gray, box):
    x, y, w, h = box
    return cv2.resize(gray[y:y + h, x:x + w],
                      (config.FACE_SIZE, config.FACE_SIZE))


def lbp_image(gray):
    """Give every inner pixel a pattern number from 0 to 255."""
    pixels = gray.tolist()               # a plain list of rows
    height = len(pixels)
    width = len(pixels[0])
    # 8 neighbors as (row step, column step), clockwise from top-left
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                 (1, 1), (1, 0), (1, -1), (0, -1)]
    result = []
    for y in range(1, height - 1):
        new_row = []
        for x in range(1, width - 1):
            center = pixels[y][x]
            number = 0
            weight = 1
            for dy, dx in neighbors:
                if pixels[y + dy][x + dx] >= center:
                    number = number + weight
                weight = weight * 2      # 1, 2, 4, 8 ... 128
            new_row.append(number)
        result.append(new_row)
    return result


def describe(face):
    """Count the patterns in each cell. The result is the face's signature."""
    code = lbp_image(cv2.equalizeHist(face))
    height = len(code)
    width = len(code[0])
    cells = config.GRID * config.GRID
    counts = [0] * (cells * 256)         # 256 counters for each cell
    sizes = [0] * cells                  # number of pixels in each cell
    for y in range(height):
        for x in range(width):
            cell_row = y * config.GRID // height
            cell_column = x * config.GRID // width
            cell = cell_row * config.GRID + cell_column
            position = cell * 256 + code[y][x]
            counts[position] = counts[position] + 1
            sizes[cell] = sizes[cell] + 1

    signature = []
    for position in range(len(counts)):
        cell = position // 256
        signature.append(counts[position] / sizes[cell])
    return signature


def distance(a, b):
    """Chi-square distance. 0 = identical, 1 = completely different."""
    total = 0.0
    for i in range(len(a)):
        if a[i] + b[i] > 0:              # never divide by zero
            difference = a[i] - b[i]
            total = total + difference * difference / (a[i] + b[i])
    return total / (2 * config.GRID * config.GRID)


class Recognizer:
    def __init__(self):
        self.known = []   # list of (name, signature)

    def load(self):
        """Read the saved photos from data/faces/<name>/."""
        self.known = []
        if not os.path.isdir(config.FACES_DIR):
            return
        for name in sorted(os.listdir(config.FACES_DIR)):
            folder = os.path.join(config.FACES_DIR, name)
            if not os.path.isdir(folder):
                continue
            for filename in sorted(os.listdir(folder)):
                image = cv2.imread(os.path.join(folder, filename),
                                   cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    self.known.append((name, describe(image)))

    def identify(self, face, threshold):
        """Return (name or None, distance to the closest saved face)."""
        signature = describe(face)
        best_name = None
        best = 1.0
        for name, saved in self.known:
            d = distance(signature, saved)
            if d < best:
                best = d
                best_name = name
        if best > threshold:
            best_name = None
        return best_name, best