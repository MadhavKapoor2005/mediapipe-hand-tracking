"""
################# EXPLAINED WORKING ########################

V1: Recognising the hand
    1. Opens webcam
    2. Converts each frame to a Mediapipe image
    3. Ask Mediapipe to spot the hand landmarks
    4. Then drawing on those landmarks onto the OpenCV frame


"""


import time                                 ## to display the fps and timestamps
from pathlib import Path                    ## cleaner way to represent the file paths

import cv2                                  ## OpenCV, handles the webcam, drawing, window, text, image etc,.
import mediapipe as mp                      ## The hand tracking library

MODEL_PATH = Path("hand_landmarker.task")   ## Initializing the model path for a pretrained model
"""
The model by default labels each landmark with an index
0 = wrist
1-4 = thumb
5-8 = index finger
9-12 = middle finger
13-16 = ring finger
17-20 = pinky
"""

## 21 landmarks, each pair in the list represents the indexes which needs to be joined with a line
HAND_CONNECTIONS = [ 
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def draw_hand_landmarks(frame, hand_landmarks):
    """Draw one hand's landmarks and the joining line on an OpenCV frame."""
    frame_height, frame_width, _ = frame.shape

    # Convert normalized landmark coordinates into pixel coordinates.
    points = []
    for landmark in hand_landmarks:
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        points.append((x, y))

    # Draw lines between connected landmarks.
    for start_index, end_index in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_index],
            points[end_index],
            (0, 255, 0),   ## colour format is BGR
            2,
        )

    # Draw a small circle for each landmark.
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)        ## negative thickness filles the circle


def main():
    if not MODEL_PATH.exists():
        print(f"Error: Model file not found: {MODEL_PATH}")
        print("Download hand_landmarker.task and place it in this folder.")
        return

    # Open the default webcam. Use 0 for the built-in or first connected camera.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Create the MediaPipe Hand Landmarker using the newer Tasks API.
    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,                     ## sending video frames not single images
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    previous_time = 0
    start_time = time.time()
    last_timestamp_ms = 0

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        """
        Main loop: 
            get webcam frame
            mirror it
            convert BGR → RGB
            wrap for MediaPipe
            run hand landmark model
            convert landmark coords to pixels
            draw dots/lines
            show frame
            repeat
        """
        while True:
            # Read one frame from the webcam.
            success, frame = cap.read()

            if not success:
                print("Error: Could not read frame from webcam.")
                break

            # Flip the frame horizontally so it behaves like a mirror.
            frame = cv2.flip(frame, 1)

            # MediaPipe expects RGB images, while OpenCV uses BGR by default.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Video mode needs a timestamp for each frame.
            timestamp_ms = int((time.time() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            # Detect hands and hand landmarks in the current frame.
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # If hands are detected, draw their landmarks on the frame.
            for hand_landmarks in result.hand_landmarks:
                draw_hand_landmarks(frame, hand_landmarks)

            # Calculate frames per second.
            current_time = time.time()
            fps = 1 / (current_time - previous_time) if previous_time else 0
            previous_time = current_time

            # Show the FPS value in the top-left corner.
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            # Display the webcam feed with hand landmarks.
            cv2.imshow("Hand Tracking", frame)

            # Press q to quit.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # Release the webcam and close the display window.
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
