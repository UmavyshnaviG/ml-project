# Importing necessary libraries
import numpy as np
import pickle as pkl
import streamlit as st
import base64

# Load the trained model
model = pkl.load(open('MIPML.pkl', 'rb'))

# Function to add local background image using base64
def add_bg_from_local(image_file):
    with open(image_file, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
        }}
        .main-title {{
            color: white;
            font-size: 36px;
            text-align: center;
            background-color: rgba(0, 0, 0, 0.5);
            padding: 10px;
            border-radius: 10px;
        }}
        /* Style for white widget labels */
        label, .css-1cpxqw2, .st-af {{
            color: white !important;
            font-weight: bold;
        }}
        .result-box {{
            background-color: rgba(255, 255, 255, 0.85);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            color: #006400;
            margin-top: 20px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Add background image
add_bg_from_local("medical_bg.jpg")  # Make sure this image is in the same folder

# Page title
st.markdown('<div class="main-title">Medical Insurance Premium Predictor</div>', unsafe_allow_html=True)

# Input widgets
gender = st.selectbox('Choose Gender', ['Female', 'Male'])
smoker = st.selectbox('Are you a smoker?', ['Yes', 'No'])
region = st.selectbox('Choose Region', ['SouthEast', 'SouthWest', 'NorthEast', 'NorthWest'])
age = st.slider('Enter Age', 5, 80)
bmi = st.slider('Enter BMI', 5, 100)
children = st.slider('Choose No of Childrens', 0, 5)

# Predict button
if st.button('Predict'):
    # Preprocess input
    gender = 0 if gender == 'Female' else 1
    smoker = 1 if smoker == 'Yes' else 0
    region_dict = {'SouthEast': 0, 'SouthWest': 1, 'NorthEast': 2, 'NorthWest': 3}
    region = region_dict[region]

    input_data = (age, gender, bmi, children, smoker, region)
    input_data_array = np.asarray(input_data).reshape(1, -1)
    predicted_prem = model.predict(input_data_array)[0]

    # Display result
    st.markdown(
        f'<div class="result-box">Insurance Premium will be {round(predicted_prem, 2)} USD Dollars</div>',
        unsafe_allow_html=True
    )
