import cv2
import numpy as np

def detect_plate(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image not found!Check the file path.")
        return
    
    img = cv2.resize(img, (800, 600))
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    edged = cv2.Canny(blurred, 50, 200)
    
    _, thresh = cv2.threshold(edged, 127, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
 
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    plate_contour = None
    
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        if len(approx) == 4:
            plate_contour = approx
            break
            
    if plate_contour is not None:
        cv2.drawContours(img, [plate_contour], -1, (0, 255, 0), 3)
        print("License plate candidate detected!")
    else:
        print("License plate not found. Threshold parameters may need adjustment.")

    cv2.imshow("1. Edged", edged)
    cv2.imshow("2. Detected Plate", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_plate("data/test_images/test1.jpg")