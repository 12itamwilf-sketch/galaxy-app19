# 1. התקנות בלבד
!pip install -q streamlit fastai

# 2. חיבור לדרייב
from google.colab import drive
drive.mount('/content/drive')

import os
import pathlib
import streamlit as st

# 3. יצירת קוד האפליקציה (app.py)
# (הקוד נשאר כמעט זהה, רק הסרנו את התלות ב-ngrok)
app_code = r"""
import streamlit as st
from fastai.vision.all import *
import pathlib
import PIL.Image

pathlib.WindowsPath = pathlib.PosixPath

st.set_page_config(page_title="Galaxy Classifier", page_icon="🌌")
st.title("🌌 Galaxy Morphological Classifier")

@st.cache_resource
def load_model():
    return load_learner("/content/drive/MyDrive/weizmann/GraduationProject/model/fastai_classification_model_galaxies_dan_v4.7.pkl")

learn = load_model()

uploaded_file = st.file_uploader("בחר תמונה...", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    img = PILImage.create(uploaded_file)
    st.image(uploaded_file, caption="הגלקסיה שנבדקה", use_column_width=True)
    pred, pred_idx, probs = learn.predict(img)
    st.subheader(f"תוצאה: :green[{pred}]")
    st.write(f"רמת ביטחון: {probs[pred_idx]*100:.2f}%")
"""

with open("app.py", "w") as f:
    f.write(app_code)

# 4. הרצה ישירה
!streamlit run app.py