import requests

url = 'http://localhost:5000/predict'
files = {'file': open('data/real/rare_disease/person1000_bacteria_2931.jpeg', 'rb')}

try:
    response = requests.post(url, files=files)
    print("Status Code:", response.status_code)
    print("Response JSON:", response.json())
except Exception as e:
    print("Error:", e)
    print("Raw Response:", response.text)
