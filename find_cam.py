import cv2 as cv

cap = cv.VideoCapture(1, cv.CAP_DSHOW)

if not cap.isOpened():
    print("FAILED TO OPEN CAMERA")
    exit(1)

cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera opened, entering loop")

while True:
    ret, frame = cap.read()

    if not ret:
        print("FAILED TO READ FRAME")
        break

    cv.imshow("External Camera", frame)

    # THIS LINE IS REQUIRED
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
