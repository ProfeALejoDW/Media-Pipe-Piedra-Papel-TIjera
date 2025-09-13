import cv2
import mediapipe as mp
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camara = cv2.VideoCapture(0)
camara.set(3, 1280)
camara.set(4, 720)

cv2.namedWindow('ppt', cv2.WINDOW_NORMAL)

while True:
    ret, frame = camara.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = hands.process(rgb)

    esperando = "Esperando"

    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:
            h, w, _ = frame.shape
            puntos = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                puntos.append((id, cx, cy))

            dedos = []
            for id_punta, id_base in [(8, 6), (12, 10), (16, 14), (20, 18)]:
                if puntos[id_punta][1] < puntos[id_base][1]:
                    dedos.append(1)
                else:
                    dedos.append(0)

            if dedos == [0, 0, 0, 0]:
                esperando = "PIEDRA"
            elif dedos == [1, 1, 0, 0]:
                esperando = "TIJERA"
            elif dedos == [1, 1, 1, 1]:
                esperando = "PAPEL"
            elif dedos ==[1,0,0,1]:
                esperando = "CACHITO"
                os.system("mspaint")
            else:
                esperando = "Elije un gesto"

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Eleccion: {esperando}", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

    cv2.imshow('ppt', frame)

    if cv2.waitKey(1) & 0xFF == ord('k'):
        break

camara.release()
cv2.destroyAllWindows()

    
    
    
    
    
    
    