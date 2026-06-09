import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # width
cap.set(4, 720)   # height

# Hand detector
detector = HandDetector(detectionCon=0.8, maxHands=1)

# Canvas for drawing
canvas = np.zeros((720, 1280, 3), np.uint8)

# Drawing variables
drawColor = (255, 0, 255)  # default pink
brushThickness = 10
eraserThickness = 50
xp, yp = 0, 0  # previous points

try:
    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)  # flip image for mirror effect
        hands, img = detector.findHands(img)

        if hands:
            hand = hands[0]
            lmList = hand["lmList"]  # list of 21 hand landmarks
            fingers = detector.fingersUp(hand)

            x1, y1 = lmList[8][:2]  # index finger tip

            # If only index finger is up -> Drawing Mode
            if fingers[1] == 1 and fingers[2] == 0:
                cv2.circle(img, (x1, y1), 10, drawColor, cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(img, (xp, yp), (x1, y1), drawColor, brushThickness)
                cv2.line(canvas, (xp, yp), (x1, y1), drawColor, brushThickness)
                xp, yp = x1, y1

            # If both index and middle fingers are up -> Eraser Mode
            elif fingers[1] == 1 and fingers[2] == 1:
                cv2.circle(img, (x1, y1), 10, (0, 0, 0), cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(img, (xp, yp), (x1, y1), (0, 0, 0), eraserThickness)
                cv2.line(canvas, (xp, yp), (x1, y1), (0, 0, 0), eraserThickness)
                xp, yp = x1, y1

            else:
                xp, yp = 0, 0

        # Merge canvas with the camera feed
        imgGray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, imgInv)
        img = cv2.bitwise_or(img, canvas)

        # Display
        cv2.imshow("Drawing Pad", img)
        cv2.imshow("Canvas", canvas)
        key = cv2.waitKey(1)

        # Press 'c' to clear canvas
        if key == ord('c'):
            canvas = np.zeros((720, 1280, 3), np.uint8)

except KeyboardInterrupt:
    print("\n[INFO] Ctrl+C pressed. Exiting gracefully...")

finally:
    cap.release()
    cv2.destroyAllWindows()
