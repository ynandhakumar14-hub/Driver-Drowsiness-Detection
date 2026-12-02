import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import winsound

print("Program Started...")

# initialize pygame mixer

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear


# Threshold values
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 10

COUNTER = 0

print("Loading face detector...")

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    "model/shape_predictor_68_face_landmarks.dat"
)

# eye landmark indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

print("Starting camera...")

# camera start (index 0 + windows backend)
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    print("Camera not detected")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame not captured")
        break

    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)

    for face in faces:

        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        # draw eye contours
        leftHull = cv2.convexHull(leftEye)
        rightHull = cv2.convexHull(rightEye)

        cv2.drawContours(frame, [leftHull], -1, (0,255,0), 1)
        cv2.drawContours(frame, [rightHull], -1, (0,255,0), 1)

        if ear < EYE_AR_THRESH:

            COUNTER += 1

            if COUNTER >= EYE_AR_CONSEC_FRAMES:

                cv2.putText(
                    frame,
                    "DROWSINESS ALERT!",
                    (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    2
                )

                # play alarm safely
                winsound.Beep(1000, 1000)
        else:
            COUNTER = 0

    cv2.imshow("Driver Monitor", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()