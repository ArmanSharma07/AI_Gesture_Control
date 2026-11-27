import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Track up to 2 hands simultaneously
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Fingertip and corresponding knuckle (PIP) joint IDs
# Thumb: (4, 2), Index: (8, 6), Middle: (12, 10), Ring: (16, 14), Pinky: (20, 18)
finger_pairs = [(4, 2), (8, 6), (12, 10), (16, 14), (20, 18)]

def get_distance(p1, p2):
    """Calculates 2D Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    total_fingers = 0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the skeleton
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get pixel coordinates for all 21 points
            lm_list = []
            for lm in hand_landmarks.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            if len(lm_list) == 21:
                wrist = lm_list[0]
                pinky_mcp = lm_list[17] # Base of pinky finger

                # 1. Four fingers (Index, Middle, Ring, Pinky)
                # If tip distance to wrist > knuckle distance to wrist, finger is extended
                for tip_id, pip_id in finger_pairs[1:]:
                    dist_tip = get_distance(lm_list[tip_id], wrist)
                    dist_pip = get_distance(lm_list[pip_id], wrist)
                    if dist_tip > dist_pip:
                        total_fingers += 1

                # 2. Thumb logic (Distance to pinky base knuckle)
                # When thumb is folded across the palm, it gets close to landmark 17
                dist_thumb_tip = get_distance(lm_list[4], pinky_mcp)
                dist_thumb_joint = get_distance(lm_list[3], pinky_mcp)
                if dist_thumb_tip > dist_thumb_joint:
                    total_fingers += 1

    # Display total count from all visible hands
    cv2.rectangle(frame, (20, 20), (260, 110), (0, 0, 0), cv2.FILLED)
    cv2.putText(
        frame,
        f"Count: {total_fingers}",
        (35, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (0, 255, 0),
        3
    )

    cv2.imshow("Multi-Hand Gesture Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()