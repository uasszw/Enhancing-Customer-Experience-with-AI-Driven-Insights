import streamlit as st
import pandas as pd
from src.data_prep import load_data, basic_clean, make_features
from src.modeling import segment_customers, train_churn_model

st.title("AI-Driven Customer Insights")

path = st.text_input("CSV path", "data/raw/customers.csv")
if st.button("Run Insights"):
    df = load_data(path)
    df = basic_clean(df)
    feats = make_features(df)
    seg = segment_customers(feats)
    st.subheader("Segments (head)")
    st.dataframe(seg.head())
    clf, report, auc = train_churn_model(feats)
    st.subheader("Churn Model — AUC")
    st.write(auc)
    st.success("Done!")
