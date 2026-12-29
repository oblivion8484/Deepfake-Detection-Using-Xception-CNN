import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model(
    r"training_output\deepfake_xception.keras",
    compile=False
)

path = input("Image path: ")

img = Image.open(path).convert("RGB").resize((299, 299))
img = np.array(img, dtype=np.float32)
img = np.expand_dims(img, axis=0)

prediction = model.predict(img, verbose=0)

print("Raw model output:", prediction)
print("Fake probability:", float(prediction[0][0]))