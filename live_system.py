import cv2, face_recognition, os
from ultralytics import YOLO

# --- INITIALIZE AI AND DATABASE ---
model = YOLO(r"D:\Security_Project\runs\classify\train\weights\best.pt")
db_path, IMG_SIZE = r"D:\Security_Project\database", (112, 112)

known_encodings, known_names = [], []
for file in os.listdir(db_path):
    if file.endswith((".jpg", ".png")):
        img = face_recognition.load_image_file(os.path.join(db_path, file))
        known_encodings.append(face_recognition.face_encodings(img)[0])
        # Removes "_partial" from the name if you use the database hack (e.g. raman_partial.jpg -> raman)
        known_names.append(os.path.splitext(file)[0].split('_')[0])

cascade_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
cap = cv2.VideoCapture(0)

print("System Active. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    face_locs = face_recognition.face_locations(frame)
    face_encs = []
    is_extreme_failsafe = False

    # 1. DUAL-ENGINE FALLBACK LOGIC
    if len(face_locs) == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade_alt2.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            for (x, y, w, h) in faces: face_locs.append((y, x+w, y+h, x)) 
            face_encs = [None] * len(face_locs)
        else:
            # ULTIMATE FAILSAFE (For fully covered faces above the nose)
            h_frame, w_frame = frame.shape[:2]
            crop_size = min(w_frame, h_frame) // 2
            center_x, center_y = w_frame // 2, h_frame // 2
            top, bottom = max(0, center_y - crop_size), min(h_frame, center_y + crop_size)
            left, right = max(0, center_x - crop_size), min(w_frame, center_x + crop_size)
            
            face_locs.append((top, right, bottom, left))
            face_encs = [None]
            is_extreme_failsafe = True
    else:
        face_encs = face_recognition.face_encodings(frame, face_locs)

    # 2. PROCESS DETECTIONS
    for face_loc, face_enc in zip(face_locs, face_encs):
        top, right, bottom, left = [int(i) for i in face_loc]
        
        # --- THE FIX: RELAXED IDENTITY TOLERANCE ---
        name, is_allowed = "Unknown", False
        if face_enc is not None:
            # We increase tolerance from 0.6 to 0.65 to help it recognize you even if your mouth is covered
            matches = face_recognition.compare_faces(known_encodings, face_enc, tolerance=0.65)
            if True in matches:
                name, is_allowed = known_names[matches.index(True)], True

        # Apply 25% Padding for YOLO
        h_frame, w_frame = frame.shape[:2]
        pad_y, pad_x = int((bottom - top) * 0.25), int((right - left) * 0.25)
        new_top, new_bottom = max(0, top - pad_y), min(h_frame, bottom + pad_y)
        new_left, new_right = max(0, left - pad_x), min(w_frame, right + pad_x)
        
        face_roi_resized = cv2.resize(frame[new_top:new_bottom, new_left:new_right], IMG_SIZE)
        
        try:
            # YOLO Classification
            results = model(face_roi_resized, verbose=False)
            status = results[0].names[results[0].probs.top1] 
            confidence = results[0].probs.top1conf.item()

            if is_extreme_failsafe:
                if status == 'masked' and confidence > 0.70:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 4)
                    cv2.putText(frame, "SUSPICIOUS DETECTED", (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                continue

            # --- YOUR EXACT SECURITY LOGIC MATRIX ---
            color, msg = (0, 0, 0), ""

            # Condition 1: Fully Masked (Above nose) - WHOEVER it is
            if status == 'masked':
                color, msg = (0, 0, 255), "SUSPICIOUS DETECTED"
            
            # Condition 2: Known Person
            elif is_allowed:
                if status == 'no_mask':
                    color, msg = (0, 255, 0), f"ACCESS GRANTED: {name}"
                elif status == 'partial_mask':
                    color, msg = (0, 255, 255), f"{name}: REMOVE MASK"
            
            # Condition 3: Unknown Person
            else:
                if status == 'no_mask':
                    color, msg = (255, 0, 0), "WAIT CONFIRMATION"
                elif status == 'partial_mask':
                    # Even the slightest bit of mask triggers suspicion for unknowns
                    color, msg = (0, 0, 255), "SUSPICIOUS DETECTED"

            # Render UI
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, msg, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"AI: {status}", (left, bottom+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        except Exception:
            pass

    cv2.imshow("Enterprise Hybrid AI Security", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()