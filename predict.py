#predict.py

import os
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Helper to train a baseline model if it doesn't exist
def train_and_save_fallback(model_path="best_model.joblib"):
    data = load_breast_cancer()
    X, y = data.data, data.target
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(random_state=42))
    ])
    pipeline.fit(X, y)
    joblib.dump(pipeline, model_path)
    print(f"Baseline model trained and saved as '{model_path}'!")

#STEP1: Load the saved model
def load_model(model_path="best_model.joblib"):
  if not os.path.exists(model_path):
    train_and_save_fallback(model_path)
  model=joblib.load(model_path)
  return model

#STEP2: create a reusable prediction function
def make_prediction(model,input_data):
  prediction=model.predict(input_data)
  probabilities=model.predict_proba(input_data)
  result="Malignant" if prediction[0]==0 else "Benign"
  return {
   "prediction":result,
   "probabilities":{
     "malignant":probabilities[0][0],
     "benign":probabilities[0][1]
   }
  }

#STEP 3:Run a sample prediction when executed directly
if __name__=="__main__":
  model=load_model()
  data=load_breast_cancer()
  feature_names=data.feature_names
  sample_input={}
  sample_input["mean radius"]=15.0
  sample_input["mean texture"]=18.0
  sample_input["mean perimeter"]=100.0

  # We need to ensure the DataFrame has all expected columns,
  # filling missing columns with a default value (e.g. 0.0) so the model can predict
  full_input = {col: sample_input.get(col, 0.0) for col in feature_names}
  input_df=pd.DataFrame(
    [full_input],
    columns=feature_names
  )
  output=make_prediction(model,input_df)
  print("Model loaded successfully!")
  print("\nPrediction:",output["prediction"])
  print("\nPrediction Probabilities:")
  print("Malignant:",output["probabilities"]["malignant"])
  print("Benign:",output["probabilities"]["benign"])
