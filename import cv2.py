import cv2
import numpy as np
import math

kordinatlar = []

# --- 1. Helper Function to Order Points (Top-Left, Top-Right, etc.) ---
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)] # Top-left
    rect[2] = pts[np.argmax(s)] # Bottom-right
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # Top-right
    rect[3] = pts[np.argmax(diff)] # Bottom-left
    
    return rect

def fare_olay_yakalayici(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(kordinatlar) < 4:
            kordinatlar.append((x, y))
            print(f"Nokta eklendi: {x}, {y}")

def nothing(x):
    pass

path = "1.jpg"
original_image = cv2.imread(path)

if original_image is None:
    print("Hata: Görsel yüklenemedi. '3.jpg' dosyasının dizinde olduğundan emin olun.")
else:
    cv2.namedWindow('Ayarlar')
    cv2.resizeWindow('Ayarlar', 500, 400)
    
    # Resize and crop initial setup
    original_image = cv2.resize(original_image, (640, 480))
    original_image = original_image[:420, :] # Initial crop as per your code
    
    # We keep a clean copy so circles don't ruin the processing
    clean_image = original_image.copy()

    # Trackbars
    cv2.createTrackbar('Threshold', 'Ayarlar', 60, 255, nothing)
    cv2.createTrackbar('Blur_Size', 'Ayarlar', 7, 15, nothing)
    cv2.createTrackbar('H_Threshold', 'Ayarlar', 50, 200, nothing)
    cv2.createTrackbar('Min_Line_Len', 'Ayarlar', 50, 300, nothing)
    
    cv2.namedWindow("res")
    cv2.setMouseCallback("res", fare_olay_yakalayici)

    while True:
        # Create a display image to show circles without modifying the source permanently
        display_img = clean_image.copy()
        
        # Draw selected points
        for pt in kordinatlar:
            cv2.circle(display_img, pt, 5, (255, 0, 0), -1)

        # --- CROP LOGIC ---
        # If we haven't selected 4 points yet, process the full image
        if len(kordinatlar) < 4:
            roi = clean_image.copy()
            cv2.putText(display_img, "4 Nokta Secin", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            # 1. Convert points to numpy array
            pts = np.array(kordinatlar, dtype="float32")
            
            # 2. Order points (TL, TR, BR, BL)
            rect = order_points(pts)
            (tl, tr, br, bl) = rect
            
            # 3. Calculate Width and Height of the new cropped image
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))

            # 4. Destination points for the transform
            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")

            # 5. Apply Perspective Transform
            M = cv2.getPerspectiveTransform(rect, dst)
            roi = cv2.warpPerspective(clean_image, M, (maxWidth, maxHeight))
            
            cv2.putText(display_img, "KIRPILD (Reset: 'r')", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # --- IMAGE PROCESSING (Runs on 'roi') ---
        t_val = cv2.getTrackbarPos('Threshold', 'Ayarlar')
        b_val = cv2.getTrackbarPos('Blur_Size', 'Ayarlar')
        h_val = cv2.getTrackbarPos('H_Threshold', 'Ayarlar')
        m_len = cv2.getTrackbarPos('Min_Line_Len', 'Ayarlar')

        if b_val % 2 == 0: b_val += 1

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred1 = cv2.GaussianBlur(gray, (15, 15), 0)
        _, thresh = cv2.threshold(blurred1, t_val, 255, cv2.THRESH_BINARY)
        
        masked_image = cv2.bitwise_and(roi, roi, mask=thresh)

        blurred2 = cv2.GaussianBlur(thresh, (b_val, b_val), 0)
        edges = cv2.Canny(blurred2, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, h_val, minLineLength=m_len, maxLineGap=10)

        output_img = roi.copy()
        
        if lines is not None:
            all_x1, all_y1, all_x2, all_y2 = [], [], [], []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                all_x1.append(x1); all_y1.append(y1)
                all_x2.append(x2); all_y2.append(y2)

                cv2.line(output_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                aci = math.degrees(math.atan2(y2 - y1, x2 - x1))
                cv2.putText(output_img, f"{int(abs(aci))}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            # Average calculation
            if len(all_x1) > 0:
                avg_x1 = int(np.mean(all_x1))
                avg_y1 = int(np.mean(all_y1))
                avg_x2 = int(np.mean(all_x2))
                avg_y2 = int(np.mean(all_y2))

                cv2.line(output_img, (avg_x1, avg_y1), (avg_x2, avg_y2), (0, 255, 0), 5)
                avg_angle = math.degrees(math.atan2(avg_y2 - avg_y1, avg_x2 - avg_x1))
                cv2.putText(output_img, f"ORTALAMA: {int(abs(avg_angle))} deg", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Show Results
        cv2.imshow("res", display_img) # This is the window we click on
        
        # If cropped, these windows show the cropped analysis. If not, they show full image.
        cv2.imshow('1. Maske (Binary)', thresh)
        cv2.imshow('3. Final Analiz', output_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'): # Press 'r' to reset points
            kordinatlar = []
            print("Seçim sıfırlandı.")

    cv2.destroyAllWindows()