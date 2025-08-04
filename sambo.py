import streamlit as st
import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score
#data = pd.read_csv("diabetes.csv")

header1 = st.container()
dataset = st.container()
header2 = st.container()
header3 = st.container()

with header1:
    st.title(':green[Welcome to my  Web Aplication...]')

with dataset:
    st.header(':red[Sample of Diabetes Dataset]')
    data = pd.read_csv('diabetes.csv')
    st.write(data)
    #st.write(help(data['Outcome'].value_counts))
    with header2:
        st.header(':green[Models Performance...]')
        st.subheader(':blue[The evaluation Metrics for two predictive models are displayed below:]')
        x = data.drop('Outcome', axis=1)
        y = data['Outcome']
        scaler = StandardScaler()
        scaler.fit(x)
        StandardScaler()
        Standardaze_data = scaler.transform(x)
        x_train, x_test, y_train, y_test = train_test_split(x, y,test_size = 0.2, stratify=y, random_state=2)
        x_train, x_test, y_train, y_test = train_test_split(x, y,test_size = 0.2, stratify=y, random_state=2)
        clf = svm.SVC(kernel='linear')
        clf.fit(x, y)
        st.subheader('Support Vector Machine')
        x_train_predict = clf.predict(x_test)
        accuracy = accuracy_score(x_train_predict, y_test)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write('Accuracy')
            st.write(accuracy)

        st.subheader('RandomForest')
        rf = RandomForestClassifier()
        rf.fit(x, y)
        x_train_predict = rf.predict(x_test)
        accuracy = accuracy_score(x_train_predict, y_test)
        st.write('Accuracy')
        st.write(accuracy)

    with header3:
        def diabetes_prediction(input_data):
            input_data_as_numpy_array=np.asarray(input_data)
            input_data_reshape=input_data_as_numpy_array.reshape(1,-1)
            std_data = scaler.transform(input_data_reshape)

            prediction = clf.predict(std_data)

            if(prediction == 0):
                return "Not Healthy, Diabetic:"
            else:
                return "Healthy"

        def main():
            st.title(':blue[Diabetes Checkup App...]')
            Pregnancies = st.text_input('Enter:Pregnancies')
            Glucose = st.text_input('Enter:Glucose ')
            BloodPressure = st.text_input('Enter:BloodPressure')
            SkinThickness = st.text_input('Enter:SkinThickness')
            Insulin = st.text_input('Enter:Insulin')
            BMI = st.text_input('Enter:BMI')
            DiabetesPedigreeFunction = st.text_input('Enter:DiabetesPedigreeFunction')
            Age = st.text_input('Enter:Age')
            

            test = ''

            if st.button('Prediction_Button'):
                test = diabetes_prediction([Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age])
                st.success(test)


            
if __name__ == '__main__':
    main()  # or whatever function you're calling

