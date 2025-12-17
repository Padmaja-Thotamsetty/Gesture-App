import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)

def count_fingers(hand_landmarks):
    tip_ids = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # 4 fingers
    for id in range(1, 5):
        if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    action = "Show a gesture..."

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            total_fingers = count_fingers(hand)

            if total_fingers == 5:
                action = "PLAY"
            elif total_fingers == 0:
                action = "PAUSE"
            elif total_fingers == 1:
                action = "NEXT"
            elif total_fingers == 2:
                action = "PREVIOUS"
            elif total_fingers == 3:
                action = "Zoom in"
            elif total_fingers == 4:
                action = "Zoom out"
            else:
                action = "UNKNOWN"

    cv2.putText(frame, action, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (255, 255, 255), 4)

    cv2.imshow("Gesture App", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
