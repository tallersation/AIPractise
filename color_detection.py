import cv2
import numpy as np  # Required for handling arrays/color ranges

# Use 0 if you are using the default laptop webcam. 
# Use 1 if you are using an external USB camera.
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Convert BGR (standard OpenCV color) to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 2. Define the range of Blue color in HSV
    # OpenCV Hue range is 0-179 (Red=0, Green=60, Blue=120)
    # We create a range around 120 (+/- 20)
    
    # Lower limit (Hue=100, Saturation=150, Value=0)
    # Adjust '150' down to '50' if your blue object is pale/light.
    lower_blue = np.array([100, 150, 0]) 
    
    # Upper limit (Hue=140, Saturation=255, Value=255)
    upper_blue = np.array([140, 255, 255])

    # 3. Create a mask (Binary image: White = Blue, Black = Not Blue)
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 4. (Optional) Combine the mask with the original frame to show only the blue parts
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Show the windows
    cv2.imshow('Webcam', frame)      # Original
    cv2.imshow('Blue Mask', mask)    # Black and White mask
    cv2.imshow('Result', result)     # Only the blue objects

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release() # Added parentheses here
cv2.destroyAllWindows()