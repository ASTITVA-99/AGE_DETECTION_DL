import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av

st.set_page_config(page_title="Age Detection AI", layout="centered")

st.title("🎯 Age Detection Using Deep Learning")
st.write("Real-time Age, Gender, Race & Emotion Detection")

class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.frame_count = 0
        self.info = "Analyzing..."

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        display = img.copy()

        self.frame_count += 1

        # Run DeepFace every 15 frames (performance)
        if self.frame_count % 15 == 0:
            try:
                result = DeepFace.analyze(
                    img,
                    actions=['age', 'gender', 'race', 'emotion'],
                    enforce_detection=False,
                    detector_backend='opencv'
                )

                if isinstance(result, list):
                    result = result[0]

                self.info = (
                    f"Age: {result['age']} | "
                    f"Gender: {result['dominant_gender']} | "
                    f"Race: {result['dominant_race']} | "
                    f"Emotion: {result['dominant_emotion']}"
                )

            except:
                self.info = "Detecting..."

        cv2.rectangle(display, (10, 10), (display.shape[1] - 10, 60), (0, 0, 0), -1)
        cv2.putText(display, self.info, (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return display

webrtc_streamer(
    key="age-detection",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False},
)
