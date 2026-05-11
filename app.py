import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile
import requests
import io

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Object Detection UI", layout="wide")
model = YOLO("yolov8n.pt")   # Load your model

# ------------------ SIDEBAR ------------------
option = st.sidebar.selectbox(
    "Choose Mode",
    ["Home", "Image Detection", "Video Detection", "Live Camera"]
)


# ✅ ------------------ HOME PAGE ------------------
if option == "Home":

    st.markdown("""
        <style>
            body { background-color: #000000; }

            .home-title {
                font-size: 48px;
                font-weight: 800;
                text-align: center;
                margin-bottom: -10px;
                color: #ff4d4d;
                font-family: 'Segoe UI', sans-serif;
            }
            .home-sub {
                text-align: center;
                font-size: 18px;
                color: #e6e6e6;
                margin-bottom: 20px;
            }
            .preview-box {
                background: #1a1a1a;
                padding: 15px;
                border-radius: 15px;
                width: 60%;
                margin-left: auto;
                margin-right: auto;
                border: 1px solid #333;
                box-shadow: 0 4px 15px rgba(255, 50, 50, 0.1);
            }
            .preview-title {
                color: #ff6666;
                text-align: center;
                font-size: 18px;
                margin-bottom: 10px;
            }
            .feature-box {
                background: #1a1a1a;
                padding: 25px;
                border-radius: 18px;
                border: 1px solid #333;
                box-shadow: 0 4px 15px rgba(255, 50, 50, 0.15);
                transition: 0.3s;
            }
            .feature-box:hover {
                transform: translateY(-5px);
                box-shadow: 0 4px 25px rgba(255, 70, 70, 0.25);
            }
            .feature-title {
                font-size: 22px;
                font-weight: 600;
                color: #ff6666;
                margin-bottom: 10px;
            }
            .feature-text {
                font-size: 15px;
                color: #d9d9d9;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 class='home-title'>🔥 Object Detection Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<h5 class='home-sub'>Smart • Fast • Real-Time • Powered by YOLOv8</h5>", unsafe_allow_html=True)

    # ✅ Random preview image (smaller)

    random_url = "https://picsum.photos/500/300"
    img_data = requests.get(random_url).content
    preview_img = Image.open(io.BytesIO(img_data))


    st.markdown("<div class='preview-title'>🔍 Random Sample Image</div>", unsafe_allow_html=True)
    st.image(preview_img, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ✅ Features
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div class='feature-box'>
                <div class='feature-title'>📷 Image Detection</div>
                <div class='feature-text'>Upload any picture and detect objects instantly.</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class='feature-box'>
                <div class='feature-title'>🎞 Video Detection</div>
                <div class='feature-text'>Process frame-by-frame with object tracking.</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class='feature-box'>
                <div class='feature-title'>🔴 Live Camera</div>
                <div class='feature-text'>Real-time detection through your webcam.</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><hr><br>", unsafe_allow_html=True)

    st.markdown("""
        <p style='text-align:center; color:#bfbfbf; font-size:16px;'>
            Made with ❤️ using Streamlit & YOLOv8
        </p>
    """, unsafe_allow_html=True)


# ✅ ------------------ IMAGE DETECTION ------------------
elif option == "Image Detection":

    st.title("🖼️ Image Detection")
    img_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

    if img_file:
        image = Image.open(img_file).convert("RGB")
        st.image(image, caption="Original Image", use_container_width=True)

        if st.button("Run Detection"):
            res = model.predict(np.array(image))[0]
            annotated = res.plot()

            st.image(annotated, caption="Detected Image", use_container_width=True)

            # Download detected image
            result_img = Image.fromarray(annotated)
            st.download_button(
                "Download Output",
                data=result_img.tobytes(),
                file_name="detected_image.png",
                mime="image/png"
            )


# ✅ ------------------ VIDEO DETECTION ------------------
elif option == "Video Detection":

    st.title("🎥 Video Detection")
    vid_file = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"])

    if vid_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(vid_file.read())

        if st.button("Run Detection"):
            cap = cv2.VideoCapture(tfile.name)

            out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')

            ret, frame = cap.read()
            h, w, _ = frame.shape
            out = cv2.VideoWriter(out_file.name, fourcc, 20, (w, h))

            progress = st.progress(0.0)

            while ret:
                res = model(frame)[0]
                frame = res.plot()
                out.write(frame)
                ret, frame = cap.read()

                progress.progress(min(progress.value + 0.01, 1.0))

            cap.release()
            out.release()

            st.success("✅ Video Detection Completed")

            with open(out_file.name, "rb") as f:
                st.download_button(
                    label="Download Processed Video",
                    data=f,
                    file_name="detected_video.mp4",
                    mime="video/mp4"
                )


# ✅ ------------------ LIVE CAMERA ------------------
elif option == "Live Camera":

    st.title("📸 Live Camera Detection")
    st.write("Tick the box to start webcam")

    run = st.checkbox("Start Webcam")

    cam = cv2.VideoCapture(0)
    placeholder = st.empty()

    while run:
        ret, frame = cam.read()
        if not ret:
            break

        res = model(frame)[0]
        frame = res.plot()

        placeholder.image(frame, channels="BGR", use_container_width=True)

    cam.release()