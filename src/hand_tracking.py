import cv2
import mediapipe as mp

# 1. Initialize MediaPipe Hands and Drawing modules
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Setup hand detector (tracks up to 2 hands)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# 2. Open Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not detected.")
    exit()

print("Hand tracking running. Show your hand to the camera. Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        print("Error: Unable to capture frame.")
        break

    # Flip horizontally for natural mirror behavior
    frame = cv2.flip(frame, 1)

    # MediaPipe processes images in RGB; OpenCV captures in BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame and detect landmarks
    results = hands.process(rgb_frame)

    # 3. Draw hand landmarks if detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Show result
    cv2.imshow("Hand Tracking - AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()