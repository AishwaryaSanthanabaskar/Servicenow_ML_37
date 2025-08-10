from flask import Flask,request,jsonify
import joblib

app=Flask(__name__)
model=joblib.load("incident_model.pkl")

@app.route('/')
def home():
    return "API is running. Use POST /predict."

@app.route('/predict',methods=['POST'])
def predict():
    data=request.get_json()
    print(data)
    desc= data['description'].lower()
    pred=model.predict([desc])[0]

    return jsonify({
        'Received JSON': data,
        'Category': pred
    })

if __name__=='__main__':
    app.run(port=5000)

from pyngrok import conf, ngrok

conf.get_default().ngrok_path = r"C:\ngrok.exe"  # your actual path
ngrok.connect(5000)