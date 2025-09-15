from flask import Flask, Response, request
import cv2
import mediapipe as mp
import numpy as np
import os

app = Flask(__name__)

# Initialize mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)


def overlay_transparent(background, overlay, x, y, w, h):
    overlay = cv2.resize(overlay, (w, h))
    b, g, r, a = cv2.split(overlay)
    mask = a / 255.0
    h_bg, w_bg = background.shape[:2]

    if x < 0: 
        overlay = overlay[:, -x:]
        mask = mask[:, -x:]
        w = overlay.shape[1]
        x = 0
    if y < 0: 
        overlay = overlay[-y:, :]
        mask = mask[-y:, :]
        h = overlay.shape[0]
        y = 0
    if x + w > w_bg:
        overlay = overlay[:, :w_bg - x]
        mask = mask[:, :w_bg - x]
        w = overlay.shape[1]
    if y + h > h_bg:
        overlay = overlay[:h_bg - y, :]
        mask = mask[:h_bg - y, :]
        h = overlay.shape[0]

    for c in range(0, 3):
        background[y:y+h, x:x+w, c] = (
            (1. - mask) * background[y:y+h, x:x+w, c] +
            mask * overlay[:, :, c]
        )
    return background


def rotate_image(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0,0,0,0))
    return rotated


def generate_frames(image_name=None):
    cap = cv2.VideoCapture(0)

    overlay_image = None
    if image_name:  # Agar query param aaya to load karo
        overlay_path = os.path.join("images", image_name)
        if os.path.exists(overlay_path):
            overlay_image = cv2.imread(overlay_path, cv2.IMREAD_UNCHANGED)
        else:
            print(f"[WARN] Image {overlay_path} not found. Running without overlay.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        results = face_mesh.process(rgb_frame)

        if overlay_image is not None and results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                left_eye = (int(face_landmarks.landmark[33].x * w), int(face_landmarks.landmark[33].y * h))
                right_eye = (int(face_landmarks.landmark[263].x * w), int(face_landmarks.landmark[263].y * h))

                glasses_width = int(np.linalg.norm(np.array(left_eye) - np.array(right_eye)) * 2)
                glasses_height = int(glasses_width * overlay_image.shape[0] / overlay_image.shape[1])

                x = int((left_eye[0] + right_eye[0]) / 2 - glasses_width / 2)
                y = int((left_eye[1] + right_eye[1]) / 2 - glasses_height / 1.8)

                dx = right_eye[0] - left_eye[0]
                dy = right_eye[1] - left_eye[1]
                angle = np.degrees(np.arctan2(dy, dx))

                rotated = rotate_image(overlay_image, angle)
                frame = overlay_transparent(frame, rotated, x, y, glasses_width, glasses_height)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()


@app.route('/video_feed')
def video_feed():
    image_name = request.args.get("image", None)  # Query param se image name lo
    return Response(generate_frames(image_name),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)
