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

V3: renaming the index and thumb pinch to "left-click" and similarly implementing "right-click" with index and middle finger pinch
    problem: simply cant map index thumb universally to left since its opposite on the lefft hand, hence adjustments have to be made accoridngly for both clicks and hands
        - the hands were flipped since mediapipe image is inverted, and re arm rule isn't working properly 
        - Looked at the code after a long time-> felt overwhelmed-> Took a step back, reorganised the code to improve readibility and understand the flow better             
"""


# =========================
# 1. Imports
# =========================

import time                                 ## to display the fps and timestamps
from pathlib import Path                    ## cleaner way to represent the file paths
import cv2                                  ## OpenCV, handles the webcam, drawing, window, text, image etc,.
import mediapipe as mp                      ## The hand tracking library


# =========================
# 2. Configuration constants
# =========================

MODEL_PATH = Path("hand_landmarker.task")   ## Initializing the model path for a pretrained model
PINCH_ENTER_RATIO = 0.15                    ## Pinch can start below this normalized distance
PINCH_EXIT_RATIO = 0.35                     ## Pinch can release above this normalized distance
PINCH_STABLE_FRAMES = 2                     ## Frames needed before confirming pinch/release
RELEASE_STABLE_FRAMES = 2                   ## Frames needed before confirming click release
DEBUG = False                               ## Set True to print temporary pinch debug values
DEBUG_PRINT_EVERY_FRAMES = 10               ## Print pinch debug values once every N frames


# =========================
# 3. Gesture constants
# =========================

THUMB_INDEX_GESTURE = {
    "name": "THUMB_INDEX_GESTURE",
    "finger_tip": 8,
    "click_by_hand": {
        "Right": "Left click",              ## index pinch would be left click on right hand and vice versa
        "Left": "Right click",
    },
}
THUMB_MIDDLE_GESTURE = {
    "name": "THUMB_MIDDLE_GESTURE",
    "finger_tip": 12,
    "click_by_hand": {
        "Right": "Right click",             ## Middle pinch would be right click on the right hand and vice versa 
        "Left": "Left click",
    },
}
GESTURES = [THUMB_INDEX_GESTURE, THUMB_MIDDLE_GESTURE] # list of dictionaries 
CLICK_TYPES = ["Left click", "Right click"]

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


# =========================
# 4. Helper functions
# =========================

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


def get_pinch_ratio(hand_landmarks, finger_tip_index):
    thumb_tip = hand_landmarks[4]
    finger_tip = hand_landmarks[finger_tip_index]
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    thumb_finger_distance = (
        (thumb_tip.x - finger_tip.x) ** 2
        + (thumb_tip.y - finger_tip.y) ** 2
    ) ** 0.5
    hand_size_distance = (             ## Calculating the hand size distance helps normalizing the pinch ratios, so that the pinches arent distance dependent since hand sizes can be different.  
        (wrist.x - middle_mcp.x) ** 2
        + (wrist.y - middle_mcp.y) ** 2
    ) ** 0.5

    if hand_size_distance == 0:
        return None, None, None

    return thumb_finger_distance / hand_size_distance, thumb_finger_distance, hand_size_distance

# mediapipe labels the hands according to the camera view (through result.handedness), hence its important to flip them 
def get_physical_hand_label(reported_hand_label):
    if reported_hand_label == "Left":
        return "Right"
    if reported_hand_label == "Right":
        return "Left"
    return reported_hand_label


def get_click_type(gesture, physical_hand_label):
    return gesture["click_by_hand"].get(physical_hand_label, gesture["click_by_hand"]["Right"])   ## Return right by default, if key is missing i.e, .get(key, default)


def get_click_message(click_type, action):
    return f"{click_type} {action}"

# used to approximate the pinch ratio and other values
def debug_pinch(frame_count, click_type, gesture_name, hand_owner, thumb_finger_distance, hand_size_distance, pinch_ratio, raw_pinch_condition, pinch_active):
    if not DEBUG or frame_count % DEBUG_PRINT_EVERY_FRAMES != 0:
        return

    print(
        "Debug | "
        f"click_type={click_type} | "
        f"gesture={gesture_name} | "
        f"hand_owner={hand_owner} | "
        f"thumb_finger_distance={thumb_finger_distance} | "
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

    # =========================
    # 5. MediaPipe setup
    # =========================

    # Open the default webcam 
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
    active_click_type = None
    active_click_owner = None
    candidate_click_type = None     ## Tentatively detected click type, not yet confirmed. Has to be there for specified number of frames to become the active click type.
    candidate_click_owner = None
    pinch_frames = 0
    release_frames = 0
    frame_count = 0

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        """
        Main loop: 
            get webcam frame
            keeps track of the frame count, incrementing it with each iteration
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
        # =========================
        # 6. Main webcam loop
        # =========================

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

            # =========================
            # 7. Gesture detection
            # =========================

            hand_click_values = []
            for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
                draw_hand_landmarks(frame, hand_landmarks)                                  ## Draw the hand landmarks on the frame
                physical_handedness = hand_index
                if hand_index < len(result.handedness) and result.handedness[hand_index]:   ## Checks if mediapipe has reported the hand label for this hand index
                    reported_hand = result.handedness[hand_index][0].category_name
                    physical_handedness = get_physical_hand_label(reported_hand)            ## Helper to flip the default hand label 

                click_values = {}                                                           ## ditionary to store the click values for recognised gestures for this hand
                for gesture_shape in GESTURES:
                    click_type = get_click_type(gesture_shape, physical_handedness)         ## convertes the gesture and hand info to a click type
                    pinch_ratio, thumb_distance, hand_size = get_pinch_ratio(
                        hand_landmarks,
                        gesture_shape["finger_tip"],
                    )
                    click_values[click_type] = (
                        gesture_shape["name"],
                        pinch_ratio,
                        thumb_distance,
                        hand_size,
                    )
                hand_click_values.append((physical_handedness, click_values))               ## Adds the relevant information for this hand to the list of all hands in the frame

            if not hand_click_values:                            ## No hands detected, reset all click states and counters
                active_click_type = None
                active_click_owner = None
                candidate_click_type = None
                candidate_click_owner = None
                pinch_frames = 0
                release_frames = 0
            elif active_click_type is None:                      ## No active click, check for candidate clicks
                detected_click_type = None
                detected_click_owner = None

                for click_type in CLICK_TYPES:
                    for physical_handedness, click_values in hand_click_values:              ## looks through the stored hand gesture data
                        gesture_shape, pinch_ratio, _, _ = click_values[click_type]          ## gets thegesture_shape and pinch ratio values for this click type
                        if pinch_ratio is not None and pinch_ratio < PINCH_ENTER_RATIO:
                            detected_click_type = click_type
                            detected_click_owner = (physical_handedness, gesture_shape)      ## stores which hand and gesture shape was detected for this click type
                            break
                    if detected_click_type is not None:
                        break

                if detected_click_type is not None:
                    if (
                        candidate_click_type == detected_click_type
                        and candidate_click_owner == detected_click_owner
                    ):
                        pinch_frames += 1
                    else:
                        candidate_click_type = detected_click_type          ## if the pinch detected is from the same candidate as before, then increment the pinch_frames
                        candidate_click_owner = detected_click_owner        ## else, update the candidate click type and owner to the newly detected pinch and reset pinch frame to 1
                        pinch_frames = 1
                    release_frames = 0
                else:
                    candidate_click_type = None
                    candidate_click_owner = None
                    pinch_frames = 0
                    release_frames = 0
            else:                                                                                           ## the code is no longer trying to detect a new pinch, but rather watchin the existing one
                blocked_click_type = "Right click" if active_click_type == "Left click" else "Left click"
                active_click_value = None

                for physical_handedness, click_values in hand_click_values:                                 ## find the same hand and gesture that originally started the click.
                    gesture_shape, pinch_ratio, thumb_distance, hand_size = click_values[active_click_type]
                    if (physical_handedness, gesture_shape) == active_click_owner:
                        active_click_value = (pinch_ratio, thumb_distance, hand_size)
                        break

                if active_click_value is None or active_click_value[0] is None: ## If the hand that started the click is no longer detected or the pinch ratio is invalid, cancel the click and reset all states.
                    active_click_type = None
                    active_click_owner = None
                    candidate_click_type = None
                    candidate_click_owner = None
                    pinch_frames = 0
                    release_frames = 0
                elif active_click_value[0] > PINCH_EXIT_RATIO:  ## if the ccurrent pinch ratio is above the exit threshold, it means the pinch has been released hence increment the release_frames
                    release_frames += 1
                    pinch_frames = 0
                else:
                    release_frames = 0
            
            """ 
            Now after all the above checks, we can finally confirm a click if the pinch_frames has been stable for the required number of frames and there is no active click type. 
            Similarly, we can confirm a release if the release_frames has been stable for the required number of frames and there is an active click type.
            """
            if pinch_frames >= PINCH_STABLE_FRAMES and active_click_type is None:
                print(get_click_message(candidate_click_type, "recognized"))
                active_click_type = candidate_click_type
                active_click_owner = candidate_click_owner
                candidate_click_type = None
                candidate_click_owner = None
                pinch_frames = 0
                release_frames = 0
            elif release_frames >= RELEASE_STABLE_FRAMES and active_click_type is not None:
                print(get_click_message(active_click_type, "released"))
                active_click_type = None
                active_click_owner = None
                candidate_click_type = None
                candidate_click_owner = None
                pinch_frames = 0
                release_frames = 0

            # =========================
            # 8. Display/debug output
            # =========================

            debug_click_type = active_click_type or candidate_click_type
            debug_click_owner = active_click_owner or candidate_click_owner
            debug_hand_value = None

            if debug_click_type is not None and debug_click_owner is not None:
                for physical_handedness, click_values in hand_click_values:
                    gesture_shape, pinch_ratio, thumb_distance, hand_size = click_values[debug_click_type]
                    if (physical_handedness, gesture_shape) == debug_click_owner:
                        debug_hand_value = (
                            physical_handedness,
                            gesture_shape,
                            pinch_ratio,
                            thumb_distance,
                            hand_size,
                        )
                        break

            if debug_hand_value is None and hand_click_values:
                debug_click_type = CLICK_TYPES[0]
                physical_handedness, click_values = hand_click_values[0]
                gesture_shape, pinch_ratio, thumb_distance, hand_size = click_values[debug_click_type]
                debug_hand_value = (
                    physical_handedness,
                    gesture_shape,
                    pinch_ratio,
                    thumb_distance,
                    hand_size,
                )

            if debug_hand_value is not None:
                debug_owner, debug_gesture, debug_ratio, debug_thumb_distance, debug_hand_size = debug_hand_value
                debug_pinch(
                    frame_count,
                    debug_click_type,
                    debug_gesture,
                    debug_owner,
                    debug_thumb_distance,
                    debug_hand_size,
                    debug_ratio,
                    debug_ratio is not None and debug_ratio < PINCH_ENTER_RATIO,
                    active_click_type is not None,
                )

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
