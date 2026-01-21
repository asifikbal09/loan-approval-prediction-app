import gradio as gr
import pandas as pd
import numpy as np
import pickle

# Load the trained model
with open("./loan_approval_model.pkl", "rb") as f:
    model = pickle.load(f)
    
# Logic for prediction
def predict_loan_approval(dependents,education,self_emp,income,loan_amt,loan_term,cibil,res_asset,comm_asset,lux_asset,bank_asset):
    
    input_df = pd.DataFrame([[
        dependents,
        education,
        self_emp,
        income,
        loan_amt,
        loan_term,
        cibil,
        res_asset,
        comm_asset,
        lux_asset,
        bank_asset
    ]], columns=['no_of_dependents', 'education', 'self_employed', 'income_annum',
    'loan_amount', 'loan_term', 'cibil_score', 'residential_assets_value',
    'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']
    )
    prediction = model.predict(input_df)
    return  "Your loan is " + ("Approved" if prediction[0]==1 else "Not Approved")

# Define Gradio interface   
inputs =[
    gr.Slider(0,5, step=1, label="Number of Dependents"),
    gr.Radio(choices=["Graduate", "Not Graduate"], label="Education"),
    gr.Radio(choices=["Yes", "No"], label="Self Employed"),
    gr.Number(label="Income Annually",placeholder="e.g., 50000"),
    gr.Number(label="Loan Amount",placeholder="e.g., 15000"),
    gr.Number(value=2,minimum=2,maximum=20,label="Loan Term",placeholder="in years( 2-20 )"),
    gr.Number(value=300, minimum=300, maximum=900, label="CIBIL Score",placeholder="300-900"),
    gr.Number(label="Residential Assets Value",placeholder="e.g., 40000"),
    gr.Number(label="Commercial Assets Value",placeholder="e.g., 30000"),
    gr.Number(label="Luxury Assets Value",placeholder="e.g., 20000"),
    gr.Number(label="Bank Asset Value",placeholder="e.g., 50000")
]

app = gr.Interface(
    fn=predict_loan_approval,
    inputs=inputs,
    outputs="text",
    title="Loan Approval Prediction",
    description="Enter the loan application details to predict approval status."
)

# Run the app
app.launch()