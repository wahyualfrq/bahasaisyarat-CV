import cv2
import urllib.request
import os

# Memperbaiki error FileNotFoundError dari model (masalah Environment Variable Windows)
if "SSL_CERT_FILE" in os.environ and not os.path.exists(os.environ["SSL_CERT_FILE"]):
    del os.environ["SSL_CERT_FILE"]

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import numpy as np

# Daftar koneksi titik tangan untuk digambar manual (karena drawing_utils sudah dihapus pada versi terbaru)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), 
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

def download_model_if_not_exists():
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        print("Sedang mendownload model pendeteksi tangan MediaPipe terbaru...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("Download model MediaPipe selesai!")
    return model_path

def draw_landmarks(image, hand_landmarks):
    # Menggambar garis koneksi antar titik tangan
    h, w, c = image.shape
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        try:
            x_start = int(hand_landmarks[start_idx].x * w)
            y_start = int(hand_landmarks[start_idx].y * h)
            x_end = int(hand_landmarks[end_idx].x * w)
            y_end = int(hand_landmarks[end_idx].y * h)
            cv2.line(image, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)
        except IndexError:
            pass
            
    # Menggambar titik sendi tangan
    for landmark in hand_landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

# Inisialisasi pipeline untuk klasifikasi gambar.
print("Sedang memuat model AI HuggingFace...")
processor = AutoImageProcessor.from_pretrained("RavenOnur/Sign-Language")
model = AutoModelForImageClassification.from_pretrained("RavenOnur/Sign-Language")
pipe = pipeline("image-classification", model=model, feature_extractor=processor)

# Daftar untuk menyimpan riwayat label.
label_history = []

def classify_hand_gesture(image):
    # Konversi gambar OpenCV (numpy array) menjadi gambar PIL.
    pil_image = Image.fromarray(image)
    # Gunakan pipeline untuk klasifikasi.
    results = pipe(pil_image)
    return results

def draw_label_history(image, label_history):
    # Tampilkan riwayat label di bagian bawah frame.
    h, w, _ = image.shape
    for i, label in enumerate(label_history[-5:]):  # Menampilkan 5 label terakhir
        y = h - (i + 1) * 30
        cv2.putText(image, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

def main():
    # Setup Hand Landmarker terbaru dari MediaPipe Tasks API
    model_path = download_model_if_not_exists()
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options, 
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)  # Gunakan kamera bawaan laptop/webcam terlebih dahulu
    
    if not cap.isOpened():
        print("=======\nERROR: Kamera tidak terdeteksi atau tidak bisa diakses!")
        print("Saran: Pastikan kamera tidak ditutup atau sedang dipakai aplikasi lain (seperti Zoom/Meet).")
        print("Jika Anda memakai kamera external, ubah nilai `cv2.VideoCapture(0)` menjadi `cv2.VideoCapture(1)`.\n=======")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Konversi frame ke format RGB yang didukung MediaPipe.
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        # Proses deteksi tangan.
        detection_result = detector.detect(mp_image)

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                # Gambar manual karena module drawing dihilangkan di versi baru MediaPipe
                draw_landmarks(frame, hand_landmarks)

                # Potong gambar tangan dari frame (Bounding Box)
                h, w, c = frame.shape
                xmin, ymin = 1.0, 1.0
                xmax, ymax = 0.0, 0.0
                for lm in hand_landmarks:
                    xmin = min(xmin, lm.x)
                    ymin = min(ymin, lm.y)
                    xmax = max(xmax, lm.x)
                    ymax = max(ymax, lm.y)
                
                xmin = int(xmin * w)
                ymin = int(ymin * h)
                xmax = int(xmax * w)
                ymax = int(ymax * h)

                # Tambahkan margin pada bounding box.
                margin = 20  
                xmin = max(xmin - margin, 0)
                ymin = max(ymin - margin, 0)
                xmax = min(xmax + margin, w)
                ymax = min(ymax + margin, h)
                
                hand_img = frame[ymin:ymax, xmin:xmax]

                # Gambar kotak (biru) di sekitar tangan
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)

                if hand_img.size > 0:
                    # Klasifikasikan gambar tangan (dikirim ke model AI HuggingFace)
                    # Kita juga perlu convert hand_img (BGR) ke RGB sebelon dilempar ke Huggingface
                    hand_rgb = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)
                    classification_results = classify_hand_gesture(hand_rgb)

                    if classification_results:
                        label = classification_results[0]['label']
                        confidence = classification_results[0]['score']
                        text = f'{label}: {confidence:.2f}'
                        
                        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                        text_x = xmin
                        text_y = ymax + text_size[1] + 10
                        if text_y + text_size[1] > h:
                            text_y = ymin - 10
                            
                        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        label_history.append(text)

        # Tampilkan riwayat label
        draw_label_history(frame, label_history)

        # Menampilkan jendelanya
        cv2.imshow('Pencarian Deteksi & Klasifikasi Bahasa Isyarat', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()