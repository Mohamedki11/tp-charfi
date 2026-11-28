"""Opens a laptop/USB camera or the Jetson Nano CSI camera."""
import cv2

import config


def csi_pipeline(width, height):
    """GStreamer pipeline for the ribbon-cable camera on the Jetson Nano."""
    return (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! video/x-raw, width={}, height={}, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1"
    ).format(width, height)


def open_camera(camera_type):
    if camera_type == "csi":
        pipeline = csi_pipeline(config.FRAME_WIDTH, config.FRAME_HEIGHT)
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Cannot open the camera. Check the cable, "
                           "CAMERA_TYPE and CAMERA_INDEX.")
    return cap
