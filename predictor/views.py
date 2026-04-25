import pickle
import numpy as np
from django.shortcuts import render

with open('titanic_model.pkl','rb') as f:
    model = pickle.load(f)
    
def predict(request):
    result = None
    
    if request.method == "POST":
        pclass = int(request.POST['pclass'])
        sex = int(request.POST['sex'])
        age = float(request.POST['age'])
        
        features = np.array([[pclass, sex, age]])
        
        prediction = model.predict(features)[0]
        
        result = "Survived" if prediction == 1 else "Didn't Survive"
    
    return render(request, 'predictor/predict.html', {'result': result})        