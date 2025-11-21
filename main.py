from ultralytics import YOLO
import cv2
import pytesseract
import re
import imutils
import numpy as np

# ------------------------------
# Load YOLO Indonesia model
# ------------------------------
model = YOLO(r"C:\Users\HP\Documents\belajar phyton\Capstone\model.pt") 

# setting tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ------------------------------
# Fungsi validasi plat Indonesia
# ------------------------------
def validate_plate(text):
    text = text.upper().replace(" ", "")
    text = re.sub(r"[^A-Z0-9]", "", text)

    match = re.match(r"^([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})$", text)
    if match:
        part1, num, part2 = match.groups()
        final = f"{part1} {num}"
        if part2:
            final += f" {part2}"
        return final
    return None


# =====================================================
# ANTI-SPAM SYSTEM 
# =====================================================
last_plate = None        # plat terakhir yang terdeteksi
last_status = None       # "VALID" / "INVALID"
# =====================================================


# ------------------------------
# Start camera
# ------------------------------
cap = cv2.VideoCapture(0)

cv2.namedWindow("Plate Region", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Plate Region", 400, 200)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=640)

    # ------------------------------
    # Deteksi YOLO
    # ------------------------------
    results = model(frame, verbose=False)

    plate_text = "NONE"

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # crop plate
            plate_img = frame[y1:y2, x1:x2]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # preprocessing
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            thresh = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )

            # OCR
            raw = pytesseract.image_to_string(
                thresh,
                config='--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            ).strip()

            valid = validate_plate(raw)

            if valid:
                plate_text = valid
                status = "VALID"
            else:
                plate_text = "INVALID"
                status = "INVALID"


            # =====================================================
            # PRINT HANYA JIKA BERBEDA DARI SEBELUMNYA (ANTI-SPAM)
            # =====================================================
            if plate_text != last_plate or status != last_status:
                print(f"[DETEKSI PLAT] {plate_text}")
                last_plate = plate_text
                last_status = status
            # =====================================================


            # tampilkan crop plate
            cv2.imshow("Plate Region", imutils.resize(plate_img, width=300))

    # tampilkan frame
    cv2.putText(frame, f"Plate: {plate_text}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
