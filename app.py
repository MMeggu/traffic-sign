import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2
model = load_model('traffic.keras')
def process_image(img):
    img = np.array(img.convert("RGB"))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (32, 32))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img
st.title("German Traffic Sign Recognition")
st.write("Upload an image of a traffic sign or take a photo:")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) or st.camera_input("Take a photo")
file or st.stop()
img = Image.open(file)
st.image(img, caption='Uploaded Image', use_container_width=True)
image = process_image(img)
prediction = model.predict(image)
predicted_class = np.argmax(prediction)
class_names = ['Speed limit (20km/h)', 'Speed limit (30km/h)', 'Speed limit (50km/h)', 'Speed limit (60km/h)',
               'Speed limit (70km/h)', 'Speed limit (80km/h)', 'End of speed limit (80km/h)', 'Speed limit (100km/h)',
               'Speed limit (120km/h)', 'No passing', 'No passing for vehicles over 3.5 tons',
               'Right-of-way at the next intersection', 'Priority road', 'Yield', 'Stop', 'No vehicles',
               'Vehicles over 3.5 tons prohibited', 'No entry', 'General caution', 'Dangerous curve to the left',
               'Dangerous curve to the right', 'Double curve', 'Bumpy road', 'Slippery road',
               'Road narrows on the right', 'Road work', 'Traffic signals', 'Pedestrians', 'Children crossing',
               'Bicycles crossing', 'Beware of ice/snow', 'Wild animals crossing',
               'End of all speed and passing limits', 'Turn right ahead', 'Turn left ahead', 'Ahead only',
               'Go straight or right', 'Go straight or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
               'End of no passing', 'End of no passing by vehicles over 3.5 tons']
st.write(f"Prediction: {class_names[predicted_class]}")
