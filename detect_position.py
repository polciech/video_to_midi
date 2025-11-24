import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import matplotlib.pyplot as plt
import numpy as np

import pygame.midi



MODEL_PATH = "model/efficientdet_lite0.tflite"
VIDEO_PATH = "video/birds1.mp4"


BaseOptions = mp.tasks.BaseOptions
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    max_results=5,
    running_mode=VisionRunningMode.VIDEO)

detector = ObjectDetector.create_from_options(options)


# Create a VideoCapture object and read from input file
cap = cv2.VideoCapture(VIDEO_PATH)
touched_objects = set()
frame_idx = 0

pygame.midi.init()
player = pygame.midi.Output(0)
INSTRUMENT = 0  # 0 is Acoustic Grand Piano
player.set_instrument(INSTRUMENT)



# A minor pentatonic scale, two octaves: A, C, D, E, G, A, C, D, E, G (MIDI: 57, 60, 62, 64, 67, 69, 72, 74, 76, 79)
PENTATONIC_NOTES = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79]

def y_to_pentatonic(y, height):
    # Map y (0 at top) to pentatonic notes (top = high note, bottom = low note)
    idx = int((1 - y / height) * (len(PENTATONIC_NOTES) - 1))
    return PENTATONIC_NOTES[idx]


# Check if camera opened successfully
if (cap.isOpened()== False):
    print("Error opening video file")


# Read until video is completed
while(cap.isOpened()):
    
# Capture frame-by-frame
    ret, frame = cap.read()
    if ret == True:
    # Display the resulting frame
        height, width, _ = frame.shape
        middle_x = 3* width // 4
        cv2.line(frame, (middle_x, 0), (middle_x, height), (255, 200, 100), 2)  # blue line, thickness 2

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)


        for detection in detection_result.detections:
            bbox = detection.bounding_box
            x1, y1 = int(bbox.origin_x), int(bbox.origin_y)
            x2, y2 = x1 + int(bbox.width), y1 + int(bbox.height)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            label = detection.categories[0].category_name
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            # Check if the object touches the middle line
            if x1 <= middle_x <= x2:
                obj_id = (x1, y1, x2, y2, label)
                if obj_id not in touched_objects:
                    midi_note = y_to_pentatonic((y1 + y2) // 2, height)
                    print(f"{label} touched the line at y1={y1}, y2={y2} -> Pentatonic MIDI note: {midi_note}")
                    player.note_on(midi_note, 100)
                    pygame.time.wait(50)
                    player.note_off(midi_note, 100)
                    touched_objects.add(obj_id)


        cv2.imshow('Frame', frame)
        
    # Press Q on keyboard to exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

# Break the loop
    else:
        break

# When everything done, release
# the video capture object
cap.release()

# Closes all the frames
cv2.destroyAllWindows()

player.close()
pygame.midi.quit()