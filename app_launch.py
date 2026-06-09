import cv2
import numpy as np
import math
import os
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier

# Initialize camera and model
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
classifier = Classifier("converted_keras/keras_model.h5", "converted_keras/labels.txt.txt")

offset = 20
imgSize = 300
labels = ["good job", "goodbye", "hello", "I"]
launched_apps = set()

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        imgCrop = img[y-offset:y+h+offset, x-offset:x+w+offset]
        aspectRatio = h / w

        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wGap + wCal] = imgResize
        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hGap + hCal, :] = imgResize

        prediction, index = classifier.getPrediction(imgWhite, draw=False)
        gesture = labels[index]
        print("Detected:", gesture)

        # Prevent repeated launches
        if gesture not in launched_apps:
            if gesture == "good job":
                os.system("start winword")  # MS Word
            elif gesture == "hello":
                os.system("start notepad")
            elif gesture == "goodbye":
                os.system("start calc")  # Calculator
            elif gesture == "I":
                os.system("start mspaint")

            launched_apps.add(gesture)

        cv2.putText(img, gesture, (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("App Launcher", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break