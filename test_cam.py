import cv2

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if cap.isOpened():
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    print("FPS:", fps)
    print("Resolution:", width, "x", height)

cap.release()