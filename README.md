# Hand Tracking System

Something I started last year, but felt overwhelming that time. Now I am back to finish what I started and make it even better than I planned before

I will be breaking the production of features into parts
## V1- Recognising Hand

The small but very important first step that serves as a foundation for this project. It uses a webcam to detect hands, draw MediaPipe hand landmarks, and show FPS on the video feed.


### Setup: Downloading The Model

Download the Hand Landmarker model from Google:

```text
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Save it in this project folder with this exact name:

```text
hand_landmarker.task
```

The project folder should then contain:

```text
hand_tracking.py
hand_landmarker.task
requirements.txt
README.md
```
Where the requirements text file contains the libraries required:
- `opencv-python`
- `mediapipe`

### Run

```powershell
python hand_tracking.py
```

Press `q` while the video window is focused to quit.

