from fastapi import FastAPI
# import pickle
from typing import Dict
import uvicorn
import joblib
app=FastAPI()

with open('placement_model.pkl', 'rb') as file:
    model = joblib.load(file)

@app.post('/predict',tags=['Prediction'])
def predict (input_data:Dict):
    CGPA=input_data['CGPA']
    IQ=input_data['IQ']
    Score=input_data['Score']
    prediction=model.predict([[CGPA,IQ,Score]])
    if prediction[0]==1:
        return {'placement':'Yes'}
    else:
        return {'placement':'No'}
    
if __name__=='__main__':
    uvicorn.run(app,host='127.0.0.1',port=8000)

