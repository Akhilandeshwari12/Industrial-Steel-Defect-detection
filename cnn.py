
import os
import streamlit as st
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image
from tensorflow.keras import layers, models

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🏭",
    layout="wide"
)

st.title("Industrial Surface Defect Detection Using CNN")

st.write(
    "AI-based steel surface inspection using "
    "Convolutional Neural Networks."
)

# ------------------------------------------------
# DATASET PATHS
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "train" / "images"
VALIDATION_PATH = BASE_DIR / "validation" / "images"

MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "defect_cnn.keras"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# ------------------------------------------------
# CHECK DATASET
# ------------------------------------------------

st.header("Dataset Information")

if not TRAIN_PATH.exists() or not VALIDATION_PATH.exists():

    st.error(
        "Dataset folders not found. Check train/images "
        "and validation/images paths."
    )

    st.stop()

train_classes = sorted(
    folder.name for folder in TRAIN_PATH.iterdir()
    if folder.is_dir()
)

validation_classes = sorted(
    folder.name for folder in VALIDATION_PATH.iterdir()
    if folder.is_dir()
)

if not train_classes:

    st.error(
        "No class folders found inside train/images. "
        "Images must be arranged inside class folders."
    )

    st.stop()

if train_classes != validation_classes:

    st.error(
        "Training and validation class folders do not match."
    )

    st.write("Training classes:", train_classes)
    st.write("Validation classes:", validation_classes)

    st.stop()

st.success(f"Found {len(train_classes)} defect classes")

st.write("Defect categories:", train_classes)

# ------------------------------------------------
# LOAD DATASET
# ------------------------------------------------

@st.cache_resource
def load_datasets():

    train_data = tf.keras.utils.image_dataset_from_directory(
        str(TRAIN_PATH),
        image_size=IMAGE_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=42
    )

    validation_data = tf.keras.utils.image_dataset_from_directory(
        str(VALIDATION_PATH),
        image_size=IMAGE_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    return train_data, validation_data


# ------------------------------------------------
# CNN MODEL
# ------------------------------------------------

def create_cnn(number_of_classes):

    model = models.Sequential([

        layers.Input(shape=(128, 128, 1)),

        layers.Rescaling(1.0 / 255),

        layers.Conv2D(
            32,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            64,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            128,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(0.5),

        layers.Dense(
            number_of_classes,
            activation="softmax"
        )

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ------------------------------------------------
# TRAIN CNN
# ------------------------------------------------

st.header("CNN Model Training")

if st.button("Train CNN Model"):

    with st.spinner("Loading dataset..."):

        train_data, validation_data = load_datasets()

    if train_data.class_names != train_classes:
        st.error("Dataset class order mismatch.")
        st.stop()

    st.info("Training CNN model...")

    model = create_cnn(len(train_classes))

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    )

    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        callbacks=[checkpoint]
    )

    model = tf.keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(validation_data)

    st.success("CNN training completed!")

    col1, col2 = st.columns(2)

    col1.metric(
        "Validation Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Validation Loss",
        f"{loss:.4f}"
    )

    st.line_chart({
        "Training Accuracy": history.history["accuracy"],
        "Validation Accuracy": history.history["val_accuracy"]
    })

    st.line_chart({
        "Training Loss": history.history["loss"],
        "Validation Loss": history.history["val_loss"]
    })

    st.cache_resource.clear()

# ------------------------------------------------
# IMAGE PREDICTION
# ------------------------------------------------

st.header("Upload Steel Surface Image")

uploaded_file = st.file_uploader(
    "Choose a steel surface image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Steel Surface Image",
        width=350
    )

    if st.button("Predict Defect"):

        if not MODEL_PATH.exists():

            st.warning(
                "Please train the CNN model first."
            )

        else:

            model = tf.keras.models.load_model(
                MODEL_PATH
            )

            image = image.resize(IMAGE_SIZE)

            image_array = np.array(
                image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=-1
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            prediction = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(
                np.argmax(prediction[0])
            )

            predicted_class = train_classes[
                predicted_index
            ]

            confidence = float(
                prediction[0][predicted_index] * 100
            )

            st.success(
                f"Predicted Defect: {predicted_class}"
            )

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Class-wise Prediction Scores")

            for index, class_name in enumerate(train_classes):

                score = float(prediction[0][index])

                st.write(
                    f"{class_name}: {score * 100:.2f}%"
                )

                st.progress(score)

            st.info(
                "This is an experimental image-classification "
                "result. It should be validated before industrial use."
            )
