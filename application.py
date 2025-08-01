from flask import Flask ,render_template,jsonify,request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

application= Flask(__name__)
app = application

# import ridge regressor and standered scaler pickle
ridge_model = pickle.load(open('pickle_files/ridge.pkl','rb'))
scale_model = pickle.load(open('pickle_files/scaler.pkl','rb'))


#home page
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata',methods =['GET','POST'])

def prediction():
    if request.method =='POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        DC = float(request.form.get('DC'))
        ISI = float(request.form.get('ISI'))
        BUI = float(request.form.get('BUI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        input_data = [[Temperature, RH, Ws, Rain, FFMC, DMC, DC, ISI, BUI, Classes, Region]]

        # Scale input
        scaled_input = scale_model.transform(input_data)

        # Predict FWI
        predicted_fwi = ridge_model.predict(scaled_input)

        # Return result
        return render_template('home.html', result=round(predicted_fwi[0], 2))

    else :
        return render_template('home.html')


if __name__ == '__main__':
    app.run(debug=True)
