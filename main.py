import cv2
from ultralytics import YOLO
import tkinter as tk


# load yolov8 model
model = YOLO('yolov8n.pt')

# load video
video_path = './test.mp4'
cap = cv2.VideoCapture(video_path)
ret = True

# create Tkinter window
root = tk.Tk()
root.title('My Tkinter Window')
root.geometry('400x300')

# read frames
while ret:
    ret, frame = cap.read()
    # detect objects
    # track objects
    results = model.track(frame, persist=True)

    # plot results
    frame_ = results[0].plot()
    # visualize
    cv2.imshow('frame', frame_)

    if cv2.waitKey(2) & 0xFF == ord('c'):
        break

# start Tkinter event loop
root.mainloop()

