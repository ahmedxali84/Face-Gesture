import cv2
import numpy as np

# Load the face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Extract face region
        face_roi = frame[y:y + h, x:x + w]
        hsv_roi = hsv[y:y + h, x:x + w]

        # Define HSV range for skin color
        lower_skin = np.array([0, 10, 60], dtype=np.uint8)
        upper_skin = np.array([35, 255, 255], dtype=np.uint8)

        # Create mask
        mask = cv2.inRange(hsv_roi, lower_skin, upper_skin)
        mask = cv2.GaussianBlur(mask, (7, 7), 0)

        # Apply mask to get skin pixels only
        skin_pixels = cv2.bitwise_and(face_roi, face_roi, mask=mask)

        # Compute average color of non-zero skin pixels
        skin_pixels_rgb = skin_pixels[mask > 0]
        if len(skin_pixels_rgb) > 0:
            avg_color = np.mean(skin_pixels_rgb, axis=0).astype(int)
            color_text = f"Avg Skin RGB: {tuple(avg_color)}"
            cv2.putText(frame, color_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Optional: Show color swatch
            cv2.rectangle(frame, (x, y - 40), (x + 60, y - 10), tuple(int(c) for c in avg_color), -1)

        # Optional: Show skin-only area
        cv2.imshow("Detected Skin", skin_pixels)

    # Show main output
    cv2.imshow("Face + Skin Color Info", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
