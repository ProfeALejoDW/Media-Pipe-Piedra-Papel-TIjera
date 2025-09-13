import cv2
import mediapipe as mp
import numpy as np
import math

# Inicialización de MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# Función para calcular el ángulo entre tres puntos
def angulo_dedos(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    angulo = np.arccos(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc)))
    return np.degrees(angulo)

# Función para clasificar gestos básicos
def clasificar_gesto(landmarks):
    dedos_angulo = []

    dedos_angulo.append(angulo_dedos(landmarks[0], landmarks[2], landmarks[4]))  # Pulgar
    dedos_angulo.append(angulo_dedos(landmarks[0], landmarks[6], landmarks[8]))  # Índice
    dedos_angulo.append(angulo_dedos(landmarks[0], landmarks[10], landmarks[12]))  # Medio
    dedos_angulo.append(angulo_dedos(landmarks[0], landmarks[14], landmarks[16]))  # Anular
    dedos_angulo.append(angulo_dedos(landmarks[0], landmarks[18], landmarks[20]))  # Meñique

    dedos_ext = [angulo < 65 for angulo in dedos_angulo]

    if all(dedos_ext):
        return 1  # Mano abierta
    elif not any(dedos_ext):
        return 2  # Puño
    elif dedos_ext[1] and not any(dedos_ext[i] for i in [0, 2, 3, 4]):
        return 3  # Solo índice extendido
    elif dedos_ext[1] and dedos_ext[2] and not any(dedos_ext[i] for i in [0, 3, 4]):
        return 4  # Índice y medio extendidos
    elif dedos_ext[0] and not any(dedos_ext[i] for i in [1, 2, 3, 4]):
        return 5  # Solo pulgar
    else:
        return 0  # Otro gesto

# Función para obtener nombre del gesto
def nombre_gesto(numero):
    return {
        0: "Desconocido",
        1: "Mano abierta",
        2: "Puño",
        3: "Índice",
        4: "Paz",
        5: "Pulgar"
    }.get(numero, "Desconocido")

# Captura de video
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

    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:
            puntos = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
            puntos_pixel = [(int(x * frame.shape[1]), int(y * frame.shape[0])) for x, y in puntos]

            if len(puntos_pixel) == 21:
                gesto = clasificar_gesto(puntos_pixel)
                texto = nombre_gesto(gesto)
                cv2.putText(frame, texto, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 3)

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Reconocimiento de Gestos", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

camara.release()
cv2.destroyAllWindows()
