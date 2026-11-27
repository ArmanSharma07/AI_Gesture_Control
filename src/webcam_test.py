import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not detected.")
    exit()

print("Webcam feed running. Press 'q' to exit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Error: Unable to capture frame.")
        break

    frame = cv2.flip(frame, 1)

    cv2.imshow("AI Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()