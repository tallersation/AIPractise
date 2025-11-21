import cv2
import numpy as np

# Use 0 if you are using the default laptop webcam. 
# Use 1 if you are using an external USB camera (current setting).
# Make sure to test which index works for your setup.
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    # 1. Convert BGR (standard OpenCV color) to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- Define the HSV ranges for Red, Green, and Blue ---
    
    # RED requires two ranges because Hue wraps around 0/179 in OpenCV
    # We use a higher Saturation (100) and Value (100) to ignore white/grey/black
    
    # Red Range 1 (0 to 10)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)

    # Red Range 2 (170 to 179)
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([179, 255, 255])
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Combine red masks
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # GREEN Range (Hue approx 40 to 80)
    # Hue: 40-80
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # BLUE Range (Hue approx 100 to 140)
    # Hue: 100-140
    lower_blue = np.array([100, 50, 50]) 
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # 4. Combine all color masks into one
    # Total Mask = (Red OR Green) OR Blue
    mask_rgb = cv2.bitwise_or(mask_red, mask_green)
    mask_rgb = cv2.bitwise_or(mask_rgb, mask_blue)

    # 5. Apply the combined mask to the original frame
    # The 'result' will only show objects that are red, green, or blue.
    result = cv2.bitwise_and(frame, frame, mask=mask_rgb)

    # Show the windows
    cv2.imshow('A. Original Webcam Feed', frame)      
    cv2.imshow('B. RGB Combined Mask (White = Detected Color)', mask_rgb)
    cv2.imshow('C. Detected RGB Objects', result)     

    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources
cap.release() 
cv2.destroyAllWindows()