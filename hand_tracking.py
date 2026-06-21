"""
################# ROUGH NOTES ########################

V1: Recognising the hand
    1. Opens webcam
    2. Converts each frame to a Mediapipe image
    3. Ask Mediapipe to spot the hand landmarks
    4. Then drawing on those landmarks onto the OpenCV frame

V2: Recognising the pinch with index and thumb
    a lot of false positives, when hand enters the frame:
        - tried fixing by debouncing (testing for multiple frames not just one) and hysteresis (using two thresholds instead of one) 
        - didnt work, pixel distance is unreliable, trying normalised distance
        - made a debugging test to play with ratios and dedice the desired ratios
        - working on "active gesture" so the pinch released is only dependent on the hand that did the pinch, not any other hand in the frame
        - one problem this created was even if i released the active pinch hand, it immeditately recognised the already made pinch with the other, which can be annoying, hence i will 
          implement a "re=arm" rule, which basically defines when the program is allowed to recognise a new pinch after a release.
    NOTE:
        Current implementation requires all hands to be released before a new pinch can be recognized.
        This simplifies ownership handling but may need revision if multi-click or chained gesture support is added later.

"""


import time                                 ## to display the fps and timestamps
from pathlib import Path                    ## cleaner way to represent the file paths

import cv2                                  ## OpenCV, handles the webcam, drawing, window, text, image etc,.
import mediapipe as mp                      ## The hand tracking library

MODEL_PATH = Path("hand_landmarker.task")   ## Initializing the model path for a pretrained model
PINCH_ENTER_RATIO = 0.15                    ## Pinch can start below this normalized distance
PINCH_EXIT_RATIO = 0.35                     ## Pinch can release above this normalized distance
PINCH_STABLE_FRAMES = 3                     ## Frames needed before confirming pinch/release
DEBUG = False                               ## Set True to print temporary pinch debug values
DEBUG_PRINT_EVERY_FRAMES = 10               ## Print pinch debug values once every N frames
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

    return points


def debug_pinch(frame_count, hand_owner, thumb_index_distance, hand_size_distance, pinch_ratio, raw_pinch_condition, pinch_active):
    if not DEBUG or frame_count % DEBUG_PRINT_EVERY_FRAMES != 0:
        return

    print(
        "Debug | "
        f"hand_owner={hand_owner} | "
        f"thumb_index_distance={thumb_index_distance} | "
        f"hand_size_distance={hand_size_distance} | "
        f"pinch_ratio={pinch_ratio} | "
        f"enter_threshold={PINCH_ENTER_RATIO} | "
        f"exit_threshold={PINCH_EXIT_RATIO} | "
        f"raw_pinch_condition={raw_pinch_condition} | "
        f"confirmed_pinch_state={pinch_active}"
    )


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
    pinch_active = False
    active_hand_owner = None
    pinch_candidate_owner = None
    waiting_for_all_hands_released = False
    pinch_frames = 0
    release_frames = 0
    frame_count = 0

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
            (V2) check for pinch
            show frame
            repeat
        """
        while True:
            frame_count += 1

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
            hand_pinch_values = []
            for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
                draw_hand_landmarks(frame, hand_landmarks)
                hand_owner = hand_index
                if hand_index < len(result.handedness) and result.handedness[hand_index]:
                    hand_owner = result.handedness[hand_index][0].category_name

                # Use normalized landmarks so pinch detection is less affected by camera distance.
                thumb_tip = hand_landmarks[4]
                index_tip = hand_landmarks[8]
                wrist = hand_landmarks[0]
                middle_mcp = hand_landmarks[9]

                thumb_index_distance = (
                    (thumb_tip.x - index_tip.x) ** 2
                    + (thumb_tip.y - index_tip.y) ** 2
                ) ** 0.5
                hand_size_distance = (
                    (wrist.x - middle_mcp.x) ** 2
                    + (wrist.y - middle_mcp.y) ** 2
                ) ** 0.5

                if hand_size_distance == 0:
                    hand_pinch_values.append((hand_owner, None, None, None))
                    continue

                pinch_ratio = thumb_index_distance / hand_size_distance
                hand_pinch_values.append((hand_owner, pinch_ratio, thumb_index_distance, hand_size_distance))

            if not hand_pinch_values:
                pinch_active = False
                active_hand_owner = None
                pinch_candidate_owner = None
                waiting_for_all_hands_released = False
                pinch_frames = 0
                release_frames = 0
            elif waiting_for_all_hands_released:
                all_hands_released = all(
                    pinch_ratio is not None and pinch_ratio > PINCH_EXIT_RATIO
                    for _, pinch_ratio, _, _ in hand_pinch_values
                )

                if all_hands_released:
                    waiting_for_all_hands_released = False

                pinch_candidate_owner = None
                pinch_frames = 0
                release_frames = 0
            elif not pinch_active:
                pinching_hand_owner = None

                for hand_owner, pinch_ratio, _, _ in hand_pinch_values:
                    if pinch_ratio is not None and pinch_ratio < PINCH_ENTER_RATIO:
                        pinching_hand_owner = hand_owner
                        break

                if pinching_hand_owner is not None:
                    if pinch_candidate_owner == pinching_hand_owner:
                        pinch_frames += 1
                    else:
                        pinch_candidate_owner = pinching_hand_owner
                        pinch_frames = 1
                    release_frames = 0
                else:
                    pinch_candidate_owner = None
                    pinch_frames = 0
                    release_frames = 0
            else:
                active_hand_value = None
                for hand_value in hand_pinch_values:
                    if hand_value[0] == active_hand_owner:
                        active_hand_value = hand_value
                        break

                if active_hand_value is None:
                    pinch_active = False
                    active_hand_owner = None
                    pinch_candidate_owner = None
                    waiting_for_all_hands_released = True
                    pinch_frames = 0
                    release_frames = 0
                else:
                    active_ratio = active_hand_value[1]

                    if active_ratio is None:
                        pinch_active = False
                        active_hand_owner = None
                        pinch_candidate_owner = None
                        waiting_for_all_hands_released = True
                        pinch_frames = 0
                        release_frames = 0
                    elif active_ratio > PINCH_EXIT_RATIO:
                        release_frames += 1
                        pinch_frames = 0
                    else:
                        release_frames = 0

            debug_hand_value = None
            debug_hand_owner = active_hand_owner if pinch_active else pinch_candidate_owner
            for hand_value in hand_pinch_values:
                if hand_value[0] == debug_hand_owner:
                    debug_hand_value = hand_value
                    break
            if debug_hand_value is None and hand_pinch_values:
                debug_hand_value = hand_pinch_values[0]

            if debug_hand_value is not None:
                debug_owner, debug_ratio, debug_thumb_distance, debug_hand_size = debug_hand_value
                debug_pinch(
                    frame_count,
                    debug_owner,
                    debug_thumb_distance,
                    debug_hand_size,
                    debug_ratio,
                    debug_ratio is not None and debug_ratio < PINCH_ENTER_RATIO,
                    pinch_active,
                )

            if pinch_frames >= PINCH_STABLE_FRAMES:
                print("Pinch recognized")
                pinch_active = True
                active_hand_owner = pinch_candidate_owner
                pinch_frames = 0
            elif release_frames >= PINCH_STABLE_FRAMES:
                print("Pinch released")
                pinch_active = False
                active_hand_owner = None
                pinch_candidate_owner = None
                waiting_for_all_hands_released = True
                release_frames = 0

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
