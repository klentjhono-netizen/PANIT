
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = "PANIT_FINAL_MobileNetV2.keras"

CLASS_NAMES = [
    "ERYTHRODERMIC PSORIASIS",
    "GUTTATE PSORIASIS",
    "INVERSE PSORIASIS",
    "NORMAL SKIN",
    "PLAQUE PSORIASIS",
    "PUSTULAR PSORIASIS"
]

st.set_page_config(
    page_title="PANIT | Skin Image Classification",
    page_icon="🔬",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

st.title("🔬 PANIT")
st.subheader("AI-Assisted Skin Image Classification")

st.write(
    "An experimental research prototype using "
    "a MobileNetV2 image classification model."
)

st.divider()

try:
    model = load_model()
    st.success("PANIT model loaded successfully!")
except Exception as e:
    st.error("Unable to load the PANIT model.")
    st.exception(e)
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a skin image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button(
            "CLASSIFY IMAGE",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                resized = image.resize((224, 224))

                image_array = np.array(
                    resized,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                image_array = (
                    tf.keras.applications.mobilenet_v2
                    .preprocess_input(image_array)
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                score = float(
                    predictions[predicted_index] * 100
                )

            st.divider()
            st.subheader("Classification Result")

            st.markdown(f"### {predicted_class}")

            st.metric(
                "Highest Model Score",
                f"{score:.2f}%"
            )

            st.caption(
                "This score represents the model's output, "
                "not the probability of a medical diagnosis."
            )

            st.subheader("Class Probability Scores")

            for name, value in zip(
                CLASS_NAMES,
                predictions
            ):
                percentage = float(value * 100)

                st.write(
                    f"**{name}** — {percentage:.2f}%"
                )

                st.progress(float(value))

    except Exception as e:
        st.error("Unable to process this image.")
        st.exception(e)

st.divider()

st.warning(
    "IMPORTANT: PANIT is an experimental research "
    "prototype, not a medical diagnostic tool. "
    "Its classification results must not be used "
    "for medical decisions or treatment."
)

st.caption("PANIT | MobileNetV2 | Version 1.0")
