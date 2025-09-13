import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

dedos_ids = [4, 8, 12, 16, 20]

camara = cv2.VideoCapture(0)
camara.set(3, 1280)
camara.set(4, 720)

while True:
    ret, frame = camara.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = hands.process(rgb)

    dedos_levantados = 0

    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:
            puntos = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                puntos.append((id, cx, cy))

           
            if len(puntos) >= 21:
                
                if puntos[4][1] > puntos[3][1]:
                    dedos_levantados += 1

                for id in [8, 12, 16, 20]:
                    if puntos[id][2] < puntos[id - 2][2]:
                        dedos_levantados += 1

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Dedos: {dedos_levantados}", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

    cv2.imshow("Cuenta dedos", frame)

    if cv2.waitKey(1) & 0xFF == ord('k'):
        break

camara.release()
cv2.destroyAllWindows()
