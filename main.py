import cv2
import mediapipe as mp
import numpy as np
import os

ASSETS_FOLDER = 'assets' 
IMAGE_SMILE_PATH = os.path.join(ASSETS_FOLDER, 'sonrisa.png')
IMAGE_NORMAL_PATH = os.path.join(ASSETS_FOLDER, 'normal.png')
IMAGE_OTHER_PATH = os.path.join(ASSETS_FOLDER, 'otro_gesto.png')
IMAGE_SAD_PATH = os.path.join(ASSETS_FOLDER, 'triste.png')

try:
    img_smile = cv2.imread(IMAGE_SMILE_PATH, cv2.IMREAD_UNCHANGED)
    img_normal = cv2.imread(IMAGE_NORMAL_PATH, cv2.IMREAD_UNCHANGED)
    img_other = cv2.imread(IMAGE_OTHER_PATH, cv2.IMREAD_UNCHANGED)
    img_sad = cv2.imread(IMAGE_SAD_PATH, cv2.IMREAD_UNCHANGED)

    if img_smile is None or img_normal is None or img_other is None or img_sad is None:
        raise FileNotFoundError("Una o más imágenes no se encontraron.")
except FileNotFoundError as e:
    print(f"Error cargando imágenes: {e}.")
    exit()

OVERLAY_WIDTH = 250
OVERLAY_HEIGHT = 250
img_smile = cv2.resize(img_smile, (OVERLAY_WIDTH, OVERLAY_HEIGHT), interpolation=cv2.INTER_AREA)
img_normal = cv2.resize(img_normal, (OVERLAY_WIDTH, OVERLAY_HEIGHT), interpolation=cv2.INTER_AREA)
img_other = cv2.resize(img_other, (OVERLAY_WIDTH, OVERLAY_HEIGHT), interpolation=cv2.INTER_AREA)
img_sad = cv2.resize(img_sad, (OVERLAY_WIDTH, OVERLAY_HEIGHT), interpolation=cv2.INTER_AREA)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

LIP_CORNERS_LEFT = 61
LIP_CORNERS_RIGHT = 291
LIP_UPPER_MIDDLE = 0
LIP_LOWER_MIDDLE = 17

SMILE_THRESHOLD = 0.085
OTHER_GESTURE_THRESHOLD = 0.115
SAD_THRESHOLD = -0.034

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as face_mesh:
    
    current_overlay_image = img_normal
    gesture_detected = "Normal"

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        frame_sin_malla = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=drawing_spec,
                    connection_drawing_spec=drawing_spec)
                
                h, w, _ = frame.shape
                
                left_corner = face_landmarks.landmark[LIP_CORNERS_LEFT]
                right_corner = face_landmarks.landmark[LIP_CORNERS_RIGHT]
                upper_lip = face_landmarks.landmark[LIP_UPPER_MIDDLE]
                lower_lip = face_landmarks.landmark[LIP_LOWER_MIDDLE]

                mouth_vertical_distance = abs(upper_lip.y - lower_lip.y)
                lips_corners_avg_y = (left_corner.y + right_corner.y) / 2
                mouth_curvature = upper_lip.y - lips_corners_avg_y

                if mouth_vertical_distance > OTHER_GESTURE_THRESHOLD:
                    gesture_detected = "Nooo papuuu"
                    current_overlay_image = img_other
                elif mouth_vertical_distance > SMILE_THRESHOLD:
                    gesture_detected = "Sonrisa"
                    current_overlay_image = img_smile
                elif mouth_curvature < SAD_THRESHOLD:
                    gesture_detected = "Triste"
                    current_overlay_image = img_sad 
                
                else:
                    gesture_detected = "Normal"
                    current_overlay_image = img_normal
                
                pos_x = w - OVERLAY_WIDTH - 10
                pos_y = 10
                for f in [frame, frame_sin_malla]:
                    if current_overlay_image.shape[2] == 4:
                        alpha_s = current_overlay_image[:, :, 3] / 255.0
                        alpha_l = 1.0 - alpha_s
                        for c in range(0, 3):
                            f[pos_y:pos_y+OVERLAY_HEIGHT, pos_x:pos_x+OVERLAY_WIDTH, c] = \
                                (alpha_s * current_overlay_image[:, :, c] +
                                 alpha_l * f[pos_y:pos_y+OVERLAY_HEIGHT, pos_x:pos_x+OVERLAY_WIDTH, c])
                    else:
                        f[pos_y:pos_y+OVERLAY_HEIGHT, pos_x:pos_x+OVERLAY_WIDTH] = current_overlay_image

        cv2.putText(frame, f"Gesto: {gesture_detected}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame_sin_malla, f"Gesto: {gesture_detected}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        frame_con_malla_grande = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        frame_sin_malla_grande = cv2.resize(frame_sin_malla, (1280, 720), interpolation=cv2.INTER_LINEAR)

        cv2.imshow('Detector CON Malla', frame_con_malla_grande)
        cv2.imshow('Detector SIN Malla', frame_sin_malla_grande)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()