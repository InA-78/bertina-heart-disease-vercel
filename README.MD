Heart Disease Risk Prediction System

1. Project Overview

The Heart Disease Risk Prediction System is a machine learning project developed to predict whether a patient may have heart disease based on selected health and lifestyle information.

The system uses a trained machine learning model to analyse patient information and generate a prediction through a simple web application.

2. Project Objectives
	•	To prepare and analyse a heart disease dataset.
	•	To train and compare different machine learning models.
	•	To select a model for making predictions.
	•	To develop a web application for entering patient information.
	•	To display prediction results to users.

3. Dataset Description

The project uses a synthetic hospital dataset containing 500 records and 11 columns.

The dataset includes:
	•	Age
	•	Sex
	•	Blood pressure
	•	Cholesterol
	•	Body Mass Index (BMI)
	•	Smoking status
	•	Diabetes status
	•	Physical activity
	•	Family history
	•	Stress level
	•	Heart disease (target variable)

4. Technologies Used
	•	Python
	•	Pandas
	•	NumPy
	•	Scikit-learn
	•	CatBoost
	•	XGBoost
	•	FastAPI
	•	HTML
	•	CSS
	•	JavaScript
	•	Visual Studio Code

5. Machine Learning Model

Eight machine learning algorithms were compared during model training.

CatBoost achieved the highest macro F1-score of approximately 0.618 on the selected test split.

The final trained model was saved as:

heart_disease_model.cbm

6. Application Features
	•	Patient information input form
	•	Heart disease prediction
	•	Display of prediction results
	•	Clear Form button
	•	Prediction History table
	•	Clear History button

7. How to Run the Project
	1.	Open the project folder in Visual Studio Code.
	2.	Open the terminal.
	3.	Activate the virtual environment.
	4.	Install the required packages:
pip install -r requirements.txt
	5.	Start the application:
python -m uvicorn app:app --reload
	6.	Open the application in a browser:
http://127.0.0.1:8000

8. Important Notice

This project uses a synthetic dataset and is developed for educational purposes. The model has not been medically validated and must not be used to diagnose heart disease or make healthcare decisions.