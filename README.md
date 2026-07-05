# Hand Tracking System

Something I started last year, but back then the project felt way too overwhelming. I ended up shelving it before I could get it where I wanted.

This time I am approaching it differently: building one feature at a time, understanding every part of the code, and making sure each version works before moving on.

The long-term goal is hand-based interaction using computer vision, but every feature will be built and tested separately.

## Why This Exists

This project is as much about learning computer vision as it is about building a hand-tracking system. Rather than relying entirely on generated code, I am documenting the reasoning, debugging process, and design decisions behind each feature as I build them.

AI is being used as a tool in this project, but not as a replacement for understanding. During V3, the logic started feeling overwhelming again, which is the same kind of feeling that made me stop this project last year. Instead of continuing blindly, I stepped back, went through the main loop and gesture logic, asked for explanations where needed, and added more comments so I could actually understand how the system works.

---

# Setup

## Downloading the Model

Download the Hand Landmarker model from Google:

```text
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Save it in the project folder with this exact name:

```text
hand_landmarker.task
```

The project folder should contain:

```text
hand_tracking.py
hand_landmarker.task
requirements.txt
README.md
```

---

## Requirements

Install:

- `opencv-python`
- `mediapipe`

Or install everything from:

```powershell
pip install -r requirements.txt
```

---

# Run

```powershell
python hand_tracking.py
```

Press `q` while the video window is focused to quit.

---

# Roadmap

## V1 - Recognising the Hand ✅

The small but very important first step that serves as the foundation for everything else.

### Current Functionality

- Webcam input
- Real-time hand detection
- Hand landmark tracking using MediaPipe
- Up to 2 hands tracked simultaneously
- FPS display
- Landmark visualization

### How It Works

1. Opens the webcam
2. Converts each frame into a MediaPipe image
3. Sends the frame to MediaPipe's Hand Landmarker model
4. Receives 21 hand landmarks for each detected hand
5. Draws the landmarks and hand skeleton onto the OpenCV frame
6. Displays the result in real time

---

## V2 - Recognising a Pinch ✅

After reliable hand tracking was working, the next step was detecting a pinch between the thumb and index finger.

### Current Functionality

- Detects pinch using thumb tip (landmark 4) and index fingertip (landmark 8)
- Uses normalized distance instead of raw pixel distance
- Supports multiple hands
- Uses gesture ownership so one hand's pinch does not interfere with another
- Includes a re-arm system to prevent accidental instant re-triggering

### Lessons Learned

- Raw pixel distance was unreliable
- Simple threshold detection created false positives
- Hand size normalization works much better
- Multi-hand interaction introduces state-management problems that are not obvious at first

### Current Note

After a pinch is released, all hands must be released before a new pinch can be recognized.

This simplifies gesture ownership handling and makes the detector more reliable.

This may change in future versions if support for chained gestures, double-click style interactions, or more advanced gesture systems is added.


# Development Philosophy

One thing that killed this project the first time was trying to build everything at once.

This version is intentionally being developed in small, testable steps:

```text
Track the hand
→ Detect a pinch
→ Build reliable gesture recognition
→ Then think about actions
```

Every feature should work reliably before the next one gets added.

## V3 - Left and Right Click Gesture Recognition ✅

V3 expands the original pinch detector into two separate click-style gestures.

The original thumb + index pinch was renamed to a left-click gesture, and a second gesture was added using the thumb and middle finger for right-click recognition.

This version still does not perform real mouse clicks. It only recognizes and prints the intended click action.

### Current Functionality

- Recognizes thumb + index pinch
- Recognizes thumb + middle finger pinch
- Maps gestures differently depending on which physical hand is being used
- Corrects MediaPipe handedness because the webcam frame is mirrored
- Supports left-click and right-click recognition
- Blocks opposite click types while one click type is active
- Keeps the system recognition-only for now

### Main Challenge

A thumb + index pinch cannot always mean left-click.

For a physical right hand:

```text
thumb + index  → left click
thumb + middle → right click
```

For a physical left hand:

```text
thumb + index  → right click
thumb + middle → left click
```

This required gesture mapping based on handedness rather than just the landmarks involved.

### Bugs Encountered

- MediaPipe handedness appeared flipped because the webcam image is mirrored
- Gesture ownership and re-arm logic did not initially behave as expected
- Adding a second gesture exposed edge cases that did not exist in V2

### Lessons Learned

- Handedness becomes trickier than expected once the webcam feed is mirrored
- Adding a second gesture introduces new state-management problems
- Same-click and opposite-click behavior need to be considered separately
- Readability becomes increasingly important as the project grows

### Personal Note

V3 was also the point where I hit a familiar problem.

After not looking at the project for a while, I opened the code and immediately felt overwhelmed. Ironically, this is very similar to the reason I abandoned the project the first time.

Instead of continuing to stack features on top of code I no longer understood, I took a step back and spent time going through the main loop, gesture logic, state variables, and helper functions. I reorganized parts of the file to improve readability, added more comments, and focused on understanding the flow before making further changes.

One thing I learned from this stage is that AI can help build features quickly, but understanding still has to be earned. Whenever the project starts feeling like a black box, the right move is usually to slow down and make the code understandable again before moving forward.