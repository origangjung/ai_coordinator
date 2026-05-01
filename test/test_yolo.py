from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

def open_camera():
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]

    for index in range(4):
        for name, backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                print(f"Opened camera index {index} with {name}")
                return cap
            cap.release()

    return None


cap = open_camera()
if cap is None:
    raise RuntimeError(
        "No camera could be opened. Check that your webcam is connected, "
        "enabled in Windows privacy settings, and not already in use by another app."
    )

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera opened, but no frame was received.")
        break

    results = model(frame)

    annotated = results[0].plot()

    cv2.imshow("YOLO Test", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
