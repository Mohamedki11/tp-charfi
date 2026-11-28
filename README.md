# Privacy Camera

Registered people appear clearly. Other detected faces are blurred.

## Files
| File | Job |
|---|---|
| config.py | Settings |
| camera.py | Opens the laptop/USB or CSI camera |
| face.py | Detects and recognizes faces |
| register.py | Saves photos of a person |
| main.py | Runs the privacy camera |

## Laptop
    python -m pip install -r requirements.txt
    python register.py Sara
    python main.py

On Linux or macOS the command may be `python3`.

Register: press SPACE for each photo. Change your head angle and expression a little.
Click the camera window before pressing keys.

## Tune the threshold
The number beside each face is its distance (lower = more similar).
Note the values for a registered person and for a stranger, then choose a
value between them with + and -. Write it into THRESHOLD in config.py.
If the two ranges overlap, prefer a lower value (more blurring).

## Jetson Nano (JetPack 4)
Do NOT run `pip install -r requirements.txt`. Use the system libraries.

1. Copy this folder to the Nano.
2. Check: `python3 -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"`
3. Register again with the Nano camera: `python3 register.py Sara`
4. USB camera: `python3 main.py`
   Ribbon camera: add `--camera csi` to both commands.

## Limits
- A face that is not detected (side view, far, dark) is NOT blurred.
- A stranger can be mistaken for a registered person.
- This is a demonstration, not a security system.
- Ask permission before saving photos. Delete data/faces/<name> to remove someone.
