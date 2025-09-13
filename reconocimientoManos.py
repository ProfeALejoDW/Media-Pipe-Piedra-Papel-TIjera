import cv2
import mediapipe as mp

# cerebro para controlar las manos 
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode = False,
    max_num_hands = 2,
    min_detection_confidence = 0.5,
    min_tracking_confidence = 0.5
)
mp_drawing = mp.solutions.drawing_utils

# iniciar camara 

camara = cv2.VideoCapture(0)
camara.set (3, 1280)
camara.set(4, 720)

cv2.namedWindow ("dm",cv2.WINDOW_NORMAL)

while True: 
    ret, frame = camara.read()
    if not ret:
        print(" No vale la camara")
        break
    
    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # guarde las manos que detecta 
    
    resultados = hands.process(rgb)
    
    # Dibujar la mano 
    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks,mp_hands.HAND_CONNECTIONS
            )
        
    # mostrar ventana 
    cv2.imshow(" PRograma manos",frame)
    
    if cv2.waitKey(1) & 0xFF == ord('k'):
        break

camara.release()
cv2.destroyAllWindows()

