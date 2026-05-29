import requests
import json
cgpa=float(input("Enter your CGPA: "))
iq=float(input("Enter your IQ: "))
score=float(input("Enter your score: "))
input_data = {
    "CGPA": cgpa,
    "IQ": iq,
    "Score": score
}
try:
    response=requests.post("http://localhost:8000/predict",json=input_data)
    print("Response from server:")
    print(response.json())

except requests.exceptions.RequestException as e:
    print("Error connecting to the server:", e)
