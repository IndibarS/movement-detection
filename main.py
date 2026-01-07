import cv2
import numpy as np

# Open webcam
cap = cv2.VideoCapture(0)

# Read first frame
ret, frame1 = cap.read()
ret, frame2 = cap.read()

while cap.isOpened():
    # Convert frames to grayscale
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    gray1 = cv2.GaussianBlur(gray1, (5, 5), 0)
    gray2 = cv2.GaussianBlur(gray2, (5, 5), 0)

    # Compute absolute difference
    diff = cv2.absdiff(gray1, gray2)

    # Threshold the difference
    _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

    # Remove noise using morphology
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.dilate(thresh, kernel, iterations=2)

    # Show results
    cv2.imshow("Frame 1", frame2)
    cv2.imshow("Frame Difference", diff)
    cv2.imshow("Motion Mask", thresh)

    # Shift frames
    frame1 = frame2
    ret, frame2 = cap.read()

    if not ret or cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()