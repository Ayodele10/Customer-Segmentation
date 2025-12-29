import streamlit as st
import pandas as pd
import numpy as np
import joblib



# Load the pre-trained KMeans model and scaler
Kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')


st.title("Customer Segmentation App")
st.write("Upload customer data to segment them into different clusters.")


# input fields

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income (k$)", min_value=0, max_value=200, value=50)
total_spending = st.number_input("Total spending- sum of purchases (1-100)", min_value=
1, max_value=100, value=50)
NumWebPurchases = st.number_input("Number of Web Purchases", min_value=0, max_value=100, value=10)
NumStorePurchases = st.number_input("Number of Store Purchases", min_value=0, max_value=100, value=10)
NumWebVisitsMonth = st.number_input("Number of Web Visits per month", min_value=0, max_value=500, value=50)  
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)



# Prepare the input data
input_data = pd.DataFrame({
    'Age': [age],   
    'Income': [income],
    'Total_spending': [total_spending],
    'Num_Web_Purchases': [NumWebPurchases],
    'Num_Store_Purchases': [NumStorePurchases],
    'Num_Web_Visits': [NumWebVisitsMonth],
    'Recency': [recency]
})

# Scale the input data
input_data_scaled = scaler.transform(input_data)

# Predict the cluster
if st.button("Predict Cluster"):
    cluster = Kmeans.predict(input_data_scaled)
    st.write(f"The customer belongs to Cluster: {cluster}")
    # Provide basic interpretation
    if cluster[0] == 0:
        st.write("Cluster 0: High-value customers with high spending and frequent purchases.")
    elif cluster[0] == 1:
        st.write("Cluster 1: Budget-conscious customers with moderate spending.")
    elif cluster[0] == 2:
        st.write("Cluster 2: Occasional shoppers with low spending and infrequent visits.")
    else:
        st.write("Cluster interpretation not available.")
