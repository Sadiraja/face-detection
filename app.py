import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import cv2
import numpy as np

# Streamlit page configuration
st.set_page_config(page_title="Live Skin Color Checker", layout="centered")

# Title and instructions
st.title("Live Skin Color Checker")
st.write("Click 'Start' to begin webcam capture. The app detects skin tone, labels it (e.g., 'Dark Skin' for darker tones), and shows a complementary palette.")

# Custom VideoProcessor for skin detection
class SkinColorProcessor(VideoProcessorBase):
    def __init__(self):
        # Skin detection thresholds in HSV (OpenCV: H 0-180, S/V 0-255)
        self.lower_skin = np.array([0, 58, 50])  # Approx. hue 0-20°, sat 0.23-0.68, val 0.2-1
        self.upper_skin = np.array([20, 204, 255])
        self.latest_color = "#D2B48C"  # Default neutral skin tone
        self.complementary_colors = ["#2D4B73", "#BFA080", "#C2A38C"]  # Default palette
        self.skin_label = "Skin Tone"  # Default label

    def rgb_to_hex(self, r, g, b):
        """Convert RGB to hex color code."""
        return f"#{int(r):02x}{int(g):02x}{int(b):02x}".upper()

    def is_dark_skin(self, r, g, b):
        """Check if the RGB color corresponds to a dark skin tone."""
        # Dark skin: RGB values typically <120, and low HSV value
        # Convert to HSV for additional value check
        hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0][0]
        value = hsv[2] / 255.0  # Normalize to 0-1
        return r < 120 and g < 120 and b < 120 and value < 0.4

    def get_complementary_colors(self, hex_color):
        """Generate complementary and analogous colors."""
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        return [
            self.rgb_to_hex(255 - r, 255 - g, 255 - b),  # Complementary
            self.rgb_to_hex((r * 0.9) % 255, (g * 0.9) % 255, (b * 0.9) % 255),  # Analogous 1
            self.rgb_to_hex((r * 1.1) % 255, (g * 1.1) % 255, (b * 1.1) % 255),  # Analogous 2
        ]

    def recv(self, frame):
        # Convert frame to OpenCV format (BGR)
        img = frame.to_ndarray(format="bgr24")
        
        # Convert to HSV for skin detection
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Create skin mask
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        # Get skin pixels and compute average color
        skin_pixels = img[mask == 255]
        if len(skin_pixels) > 0:
            avg_color = np.mean(skin_pixels, axis=0)
            # Convert BGR to RGB for display
            r, g, b = avg_color[2], avg_color[1], avg_color[0]
            self.latest_color = self.rgb_to_hex(r, g, b)
            self.complementary_colors = self.get_complementary_colors(self.latest_color)
            # Update label based on dark skin check
            self.skin_label = "Dark Skin" if self.is_dark_skin(r, g, b) else "Skin Tone"
        
        # Overlay mask on frame (semi-transparent red for skin)
        overlay = img.copy()
        overlay[mask == 255] = [0, 0, 255]  # Red for skin pixels
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
        
        return frame.from_ndarray(img, format="bgr24")

# Streamlit UI
col1, col2 = st.columns([3, 1])

with col1:
    # Start webcam streaming
    ctx = webrtc_streamer(
        key="skin-color-detection",
        video_processor_factory=SkinColorProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True
    )

with col2:
    st.subheader("Detected Skin Color")
    # Placeholder for dynamic color display
    color_placeholder = st.empty()
    hex_placeholder = st.empty()
    st.subheader("Complementary Palette")
    palette_placeholder = st.empty()

# Update UI with latest color data
if ctx.video_processor:
    processor = ctx.video_processor
    with color_placeholder.container():
        st.markdown(
            f'<div style="width:100%;height:80px;background-color:{processor.latest_color};border:1px solid #ccc;border-radius:8px;"></div>',
            unsafe_allow_html=True
        )
    hex_placeholder.write(f"Hex: {processor.latest_color} ({processor.skin_label})")
    with palette_placeholder.container():
        cols = st.columns(3)
        for i, color in enumerate(processor.complementary_colors):
            cols[i].markdown(
                f'<div style="width:60px;height:60px;background-color:{color};border:1px solid #ccc;border-radius:8px;"></div>',
                unsafe_allow_html=True
            )

# Instructions for tuning
st.markdown("""
**Tips for Better Detection:**
- Ensure good lighting (avoid shadows or colored lights).
- Adjust HSV thresholds (`lower_skin`, `upper_skin`) or dark skin RGB/value thresholds in `is_dark_skin` for better accuracy.
- For deployment, host on HTTPS (required for webcam access).
""")