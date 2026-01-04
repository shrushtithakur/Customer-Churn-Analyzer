import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from catboost import CatBoostClassifier
import plotly.express as px
import plotly.graph_objects as go

# ---------- Page Setup ---------- #
st.set_page_config(page_title="Churn Analyzer", layout="wide")
st.markdown("""
    <style>
    .main {background-color: #f4f6f9;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    h1 {color: #3366cc; text-align: center;}
    </style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Analyzer")
st.markdown("Analyze churn trends and build predictive models using your CSV dataset.")

# ---------- Sidebar: Upload ---------- #
st.sidebar.header("📂 Upload Your Dataset")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

# ---------- Helper Function ---------- #
def preprocess_data(df):
    if 'customerID' in df.columns:
        df.drop(['customerID'], axis=1, inplace=True)
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})
    df.dropna(inplace=True)
    return df

# ---------- Main Logic ---------- #
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        df = preprocess_data(df)

        st.success("✅ Data loaded and preprocessed successfully!")

        # ----- Layout for Metrics and Charts ----- #
        col1, col2 = st.columns(2)

        # Churn Distribution
        with col1:
            st.subheader("🔄 Churn Breakdown")
            fig = px.pie(df, names='Churn', title='Churn Distribution', hole=0.45,
                         color_discrete_sequence=px.colors.sequential.RdBu)
            st.plotly_chart(fig, use_container_width=True)

        # Box Plot for Monthly Charges
        with col2:
            st.subheader("💵 Charges by Churn")
            fig2 = px.box(df, x='Churn', y='MonthlyCharges', color='Churn',
                          title='Monthly Charges Distribution', color_discrete_map={'Yes': 'red', 'No': 'green'})
            st.plotly_chart(fig2, use_container_width=True)

        # Correlation Heatmap
        st.subheader("📌 Correlation Heatmap")
        corr = df.select_dtypes(include=np.number).corr()
        fig_corr, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig_corr)

        # Feature Engineering
        st.subheader("🧠 Model Training")
        df_encoded = pd.get_dummies(df, drop_first=True)
        target = [col for col in df_encoded.columns if 'Churn' in col][0]
        X = df_encoded.drop(columns=target)
        y = df_encoded[target]

        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train CatBoost
        model = CatBoostClassifier(verbose=0, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        st.metric("📈 Accuracy", f"{acc:.2%}")

        # Classification Report
        st.markdown("**📋 Classification Report**")
        st.text(classification_report(y_test, preds))

        # Confusion Matrix
        cm = confusion_matrix(y_test, preds)
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        st.pyplot(fig_cm)

        # Feature Importance
        st.subheader("📌 Top Features Impacting Churn")
        importances = model.get_feature_importance()
        importance_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
        top_10 = importance_df.sort_values("Importance", ascending=False).head(10)
        fig_imp = px.bar(top_10, x="Importance", y="Feature", orientation="h", color="Importance",
                         color_continuous_scale="Bluered")
        st.plotly_chart(fig_imp, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Error loading file: {e}")

else:
    st.info("👈 Please upload a CSV file containing churn data to get started.")
