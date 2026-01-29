import cv2
import time
from deepface import DeepFace

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

print("Camera started. Press Q to exit.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    display = frame.copy()

    # Run DeepFace only every 10 frames (IMPORTANT)
    if frame_count % 10 == 0:
        try:
            result = DeepFace.analyze(
                frame,
                actions=['age', 'gender', 'race', 'emotion'],
                enforce_detection=False,
                detector_backend='opencv'
            )

            if isinstance(result, list):
                result = result[0]

            info = (
                f"Age: {result['age']} | "
                f"Gender: {result['dominant_gender']} | "
                f"Race: {result['dominant_race']} | "
                f"Emotion: {result['dominant_emotion']}"
            )

        except Exception as e:
            info = "Analyzing..."

    cv2.rectangle(display, (10, 10), (950, 60), (0, 0, 0), -1)
    cv2.putText(display, info, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Age Detection Using Deep Learning", display)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
