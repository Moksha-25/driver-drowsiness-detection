import threading
import time
import winsound
from pathlib import Path

import cv2


CAMERA_INDEX = 0
CLOSED_FRAMES_THRESHOLD = 25
ALARM_FREQUENCY = 2500
ALARM_DURATION_MS = 900
ALARM_SOUND_FILE = Path(__file__).with_name("alarm.wav")

alarm_running = False


def play_alarm():
    global alarm_running

    if alarm_running:
        return

    alarm_running = True

    if ALARM_SOUND_FILE.exists():
        winsound.PlaySound(str(ALARM_SOUND_FILE), winsound.SND_FILENAME)
    else:
        winsound.Beep(ALARM_FREQUENCY, ALARM_DURATION_MS)

    alarm_running = False


def main():
    closed_frames = 0
    last_alarm_time = 0

    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"

    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    if face_cascade.empty() or eye_cascade.empty():
        print("ERROR: OpenCV cascade files load avvaledu.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Camera open avvatledu. CAMERA_INDEX ni 1 or 2 ki change chesi try cheyyi.")
        return

    print("Driver drowsiness detection started. Press 'q' to quit.")
    print(f"Alarm file: {ALARM_SOUND_FILE}")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("ERROR: Camera frame read avvatledu.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        status_text = "Face not detected"
        status_color = (0, 255, 255)
        eyes_detected = 0

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 0), 2)

            upper_face_gray = gray[y : y + h // 2, x : x + w]
            upper_face_frame = frame[y : y + h // 2, x : x + w]

            eyes = eye_cascade.detectMultiScale(
                upper_face_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(20, 20),
            )
            eyes_detected = len(eyes)

            for ex, ey, ew, eh in eyes[:2]:
                cv2.rectangle(upper_face_frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            if eyes_detected < 1:
                closed_frames += 1
            else:
                closed_frames = 0

            if closed_frames >= CLOSED_FRAMES_THRESHOLD:
                status_text = "DROWSINESS ALERT!"
                status_color = (0, 0, 255)

                now = time.time()
                if now - last_alarm_time > 1.2:
                    threading.Thread(target=play_alarm, daemon=True).start()
                    last_alarm_time = now
            else:
                status_text = "Awake"
                status_color = (0, 255, 0)
        else:
            closed_frames = 0

        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
        cv2.putText(frame, f"Eyes detected: {eyes_detected}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"Closed frames: {closed_frames}/{CLOSED_FRAMES_THRESHOLD}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Driver Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
