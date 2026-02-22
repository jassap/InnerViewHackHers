import cv2
import numpy as np
import time
import threading
import sounddevice as sd
from scipy.io.wavfile import write
from collections import deque

def run_tracker_session():
    # --- 1. INITIALIZATION ---
    model_path = "face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(
        model=model_path, config="", input_size=(640, 480),
        score_threshold=0.9, nms_threshold=0.3, top_k=5000
    )

    BUFFER_SIZE = 20 
    detection_history = deque(maxlen=BUFFER_SIZE)
    FS, audio_data = 44100, []
    
    # State management for the UI 
    state = {
        "active": False,      # Started via 'S'
        "finished": False,    # Finished via 'P'
        "focused": False, 
        "total_focus": 0, 
        "start_time": 0
    }

    def record_audio_loop():
        with sd.InputStream(samplerate=FS, channels=1) as stream:
            while not state["finished"]:
                if state["active"]:
                    data, _ = stream.read(1024)
                    audio_data.append(data.copy())

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    threading.Thread(target=record_audio_loop, daemon=True).start()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        key = cv2.waitKey(1) & 0xFF

        # --- KEYBOARD CONTROLS --- 
        if key == ord('s') and not state["active"]:
            state["active"] = True
            print(">>> Session Started")
        elif key == ord('p') and state["active"]:
            state["active"] = False
            state["finished"] = True # Ends loop to return to main.py
            if state["focused"]:
                state["total_focus"] += (time.time() - state["start_time"])
            break

        if state["active"]:
            # --- YUNET TRACKING ---
            _, faces = detector.detect(frame)
            focused_this_frame = 0

            if faces is not None:
                for face in faces:
                    r_eye = (int(face[4]), int(face[5]))
                    l_eye = (int(face[6]), int(face[7]))
                    nose = (int(face[8]), int(face[9]))

                    # Gaze Logic: Nose centering
                    eye_dist = abs(r_eye[0] - l_eye[0])
                    nose_offset = abs(nose[0] - (r_eye[0] + l_eye[0]) / 2)
                    
                    # Visual Landmarks
                    cv2.circle(frame, r_eye, 3, (0, 255, 255), -1)
                    cv2.circle(frame, l_eye, 3, (0, 255, 255), -1)
                    
                    if nose_offset < (eye_dist * 0.15):
                        focused_this_frame = 1

            detection_history.append(focused_this_frame)
            conf = sum(detection_history) / len(detection_history)

            # --- FOCUS TIMER LOGIC --- 
            if conf > 0.7:
                if not state["focused"]:
                    state["start_time"] = time.time()
                    state["focused"] = True
                curr_focus = state["total_focus"] + (time.time() - state["start_time"])
                txt, clr = f"Maintaining Focus: {curr_focus:.1f}s", (0, 255, 0)
            else:
                if state["focused"]:
                    state["total_focus"] += (time.time() - state["start_time"])
                    state["focused"] = False
                txt, clr = "Looking Away", (0, 0, 255)

            # Updated UI Labels
            cv2.putText(frame, txt, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, clr, 2)
            cv2.circle(frame, (w-30, 30), 10, (0, 0, 255), -1) # REC Dot
        
        else:
            # --- BLANK START SCREEN --- 
            frame[:] = (20, 20, 20) # Dark gray background
            cv2.putText(frame, "Pulse-Check: Ready", (w//4, h//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'S' to Start Recording", (w//4, h//2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        cv2.imshow('Pulse-Check Recording', frame)

    # --- CLEANUP & FINAL RESULTS --- 
    cap.release()
    cv2.destroyAllWindows()
    
    file_path = "test_audio.wav"
    if audio_data:
        write(file_path, FS, np.concatenate(audio_data, axis=0))
    
    print(f">>> Final Focus Time: {state['total_focus']:.1f}s")
    return file_path, state["total_focus"]