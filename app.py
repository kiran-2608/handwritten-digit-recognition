
from pathlib import Path
import json

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "digit_cnn.keras"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Handwritten Digit Recognition AI",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #ffffff;
    }

    .subtitle {
        color: #a0a0a0;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background-color: #1c2333;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #30394d;
    }

    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 45px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">✍️ Handwritten Digit Recognition</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">Deep Learning | CNN | TensorFlow | MNIST Dataset</div>',
    unsafe_allow_html=True,
)

st.write("")

st.write(
    "Recognize handwritten digits from **0 to 9** using "
    "a Convolutional Neural Network. Draw a digit or upload "
    "an image to get an instant prediction."
)

st.divider()


# =========================================================
# 4. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


if model is None:

    st.error("Trained model not found!")

    st.info("Please train your model first.")

    st.code("python train.py")

    st.stop()


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def prepare_digit(image: Image.Image) -> np.ndarray:
    """
    Convert the input image into MNIST-like 28x28 format.

    Output:
    Shape = (1, 28, 28, 1)
    Normalized pixel values = 0 to 1
    """

    image = image.convert("RGBA")

    background = Image.new(
        "RGBA",
        image.size,
        (255, 255, 255, 255),
    )

    background.alpha_composite(image)

    gray = background.convert("L")

    # Detect background color using corner pixels.

    corners = [
        gray.getpixel((0, 0)),
        gray.getpixel((gray.width - 1, 0)),
        gray.getpixel((0, gray.height - 1)),
        gray.getpixel((gray.width - 1, gray.height - 1)),
    ]

    average_background = sum(corners) / len(corners)

    # MNIST uses black background and white digits.

    if average_background > 127:
        gray = ImageOps.invert(gray)

    # Remove faint noise.

    gray = gray.point(
        lambda pixel: 255 if pixel > 35 else 0
    )

    bbox = gray.getbbox()

    if bbox is None:

        raise ValueError(
            "No digit detected. Please draw a clear digit."
        )

    digit = gray.crop(bbox)

    # Resize digit while maintaining aspect ratio.

    digit.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS,
    )

    # Create 28x28 black canvas.

    canvas = Image.new(
        "L",
        (28, 28),
        0,
    )

    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2

    canvas.paste(digit, (x, y))

    # Normalize image.

    image_array = np.asarray(
        canvas,
        dtype=np.float32,
    ) / 255.0

    return image_array.reshape(
        1, 28, 28, 1
    )


# =========================================================
# 6. PREDICTION FUNCTION
# =========================================================

def show_prediction(model, image):

    try:

        processed = prepare_digit(image)

        probabilities = model.predict(
            processed,
            verbose=0,
        )[0]

        predicted_digit = int(
            np.argmax(probabilities)
        )

        confidence = float(
            probabilities[predicted_digit]
        ) * 100

        st.divider()

        st.subheader("🎯 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                (processed[0, :, :, 0] * 255).astype("uint8"),
                caption="Processed 28 × 28 image",
                width=220,
            )

        with col2:

            st.metric(
                "Predicted Digit",
                predicted_digit,
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%",
            )

            st.progress(
                float(probabilities[predicted_digit])
            )

            st.caption(
                "Confidence is the model's predicted probability, "
                "not a guarantee of correctness."
            )

        # Probability chart.

        st.subheader("📊 Prediction Probability")

        chart_data = {
            "Digit": [
                str(i) for i in range(10)
            ],
            "Probability": probabilities,
        }

        st.bar_chart(
            chart_data,
            x="Digit",
            y="Probability",
        )

    except ValueError as error:

        st.warning(str(error))


# =========================================================
# 7. APPLICATION TABS
# =========================================================

tab_draw, tab_upload, tab_evaluation = st.tabs(
    [
        "✍️ Draw Digit",
        "📁 Upload Image",
        "📊 Model Evaluation",
    ]
)


# =========================================================
# 8. DRAW DIGIT TAB
# =========================================================

with tab_draw:

    st.subheader("Draw Your Handwritten Digit")

    st.caption(
        "Use your mouse or touch screen to draw one large digit."
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        canvas_result = st_canvas(

            fill_color="rgba(255, 255, 255, 0)",

            stroke_width=18,

            stroke_color="#000000",

            background_color="#FFFFFF",

            width=280,

            height=280,

            drawing_mode="freedraw",

            return_image_data=True,

            key="digit_canvas",
        )

        predict_button = st.button(
            "🚀 Predict Drawn Digit",
            type="primary",
            width="stretch",
        )

    with col2:

        st.info(
            """
            **How to use:**

            1. Draw a digit between 0 and 9.
            2. Make the digit large and clear.
            3. Click Predict Drawn Digit.
            4. View your prediction and confidence.
            """
        )

    # Handle prediction.

    if predict_button:

        # Read image data safely.

        image_data = (
            canvas_result.image_data
            if canvas_result is not None
            else None
        )

        if image_data is None:

            st.warning(
                "Canvas image is not available. Please draw again."
            )

        elif not np.any(
            image_data[:, :, 3] > 0
        ):

            st.warning(
                "Please draw a digit before predicting."
            )

        else:

            drawn_image = Image.fromarray(
                image_data.astype("uint8"),
                mode="RGBA",
            )

            show_prediction(
                model,
                drawn_image,
            )


# =========================================================
# 9. UPLOAD IMAGE TAB
# =========================================================

with tab_upload:

    st.subheader("Upload a Handwritten Digit")

    st.write(
        "Upload an image containing one handwritten digit."
    )

    uploaded_file = st.file_uploader(
        "Choose PNG or JPG image",
        type=[
            "png",
            "jpg",
            "jpeg",
        ],
        key="digit_upload",
    )

    if uploaded_file is not None:

        try:

            uploaded_image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                uploaded_image,
                caption="Uploaded Image",
                width=260,
            )

            if st.button(
                "🚀 Predict Uploaded Digit",
                type="primary",
            ):

                show_prediction(
                    model,
                    uploaded_image,
                )

        except Exception as error:

            st.error(
                f"Unable to process image: {error}"
            )


# =========================================================
# 10. MODEL EVALUATION TAB
# =========================================================

with tab_evaluation:

    st.subheader("📊 CNN Model Performance")

    metrics_path = (
        OUTPUT_DIR / "metrics.json"
    )

    matrix_path = (
        OUTPUT_DIR / "confusion_matrix.png"
    )

    history_path = (
        OUTPUT_DIR / "training_history.png"
    )

    if metrics_path.exists():

        with open(
            metrics_path,
            "r",
            encoding="utf-8",
        ) as file:

            metrics = json.load(file)

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Test Accuracy",
                f"{metrics['test_accuracy'] * 100:.2f}%",
            )

        with col2:

            st.metric(
                "Test Loss",
                f"{metrics['test_loss']:.4f}",
            )

        st.divider()

        # Confusion matrix.

        if matrix_path.exists():

            st.subheader("Confusion Matrix")

            st.image(
                str(matrix_path),
                caption="MNIST Test Dataset - 10,000 Images",
                width="stretch",
            )

        # Training history.

        if history_path.exists():

            st.subheader("Training History")

            st.image(
                str(history_path),
                caption="Training and Validation Accuracy/Loss",
                width="stretch",
            )

        # Classification report.

        report = metrics.get(
            "classification_report",
            {},
        )

        if report:

            st.subheader(
                "Per-Digit Classification Report"
            )

            rows = []

            for digit in map(
                str,
                range(10),
            ):

                if digit in report:

                    rows.append({

                        "Digit": digit,

                        "Precision": round(
                            report[digit]["precision"],
                            4,
                        ),

                        "Recall": round(
                            report[digit]["recall"],
                            4,
                        ),

                        "F1-score": round(
                            report[digit]["f1-score"],
                            4,
                        ),

                        "Support": report[digit]["support"],

                    })

            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
            )

    else:

        st.warning(
            "Evaluation files not found. Run python train.py."
        )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#999999;">

    **Handwritten Digit Recognition AI**

    Built with Python | TensorFlow | Keras | Streamlit | CNN

    Dataset: MNIST

    </div>
    """,
    unsafe_allow_html=True,
)
