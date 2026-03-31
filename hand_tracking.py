import cv2
import mediapipe as mp

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

# Camera start automatically
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    # Mirror effect (natural feel)
    img = cv2.flip(img, 1)

    # Convert to RGB
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand detection
    results = hands.process(imgRGB)

    # If hands detected
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            # Draw hand points + connections
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            # Example: track index finger tip (id = 8)
            h, w, c = img.shape
            x = int(handLms.landmark[8].x * w)
            y = int(handLms.landmark[8].y * h)

            # Draw circle on index finger
            cv2.circle(img, (x, y), 10, (0, 255, 0), cv2.FILLED)

    # Show output
    cv2.imshow("Hand Tracking App", img)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release
cap.release()
cv2.destroyAllWindows()
