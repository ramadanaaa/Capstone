import cv2

def start_camera():
    cap = cv2.VideoCapture(0)  # 0 = kamera default

    if not cap.isOpened():
        print("❌ Kamera tidak terdeteksi!")
        return

    print("✅ Kamera berhasil dibuka.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame tidak bisa diambil.")
            break

        # Tampilkan hanya gambar normal
        cv2.imshow("Camera Preview", frame)

        # Tekan Q untuk keluar
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
