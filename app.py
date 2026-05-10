#===============================
# DAILY EXPENSE ANALYZER APP
# ===============================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="Daily Expense Analyzer",
                   page_icon="💰",
                   layout="wide")

st.title("💰 Daily Expense Analysis & Waste Prediction App")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("myExpenses1.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Waste Expense Classification
# -------------------------------

# Rule based classification
waste_items = ['chai','coffee','juice','snacks']

df['Waste'] = np.where(
    (df['Category'] == 'friend') | (df['Item'].isin(waste_items)),
    1,
    0
)

# -------------------------------
# Data Visualization
# -------------------------------

st.subheader("📊 Expense Analysis")

col1, col2 = st.columns(2)

with col1:
    st.write("Total Spending by Item")
    fig, ax = plt.subplots()
    df.groupby('Item')['Amount'].sum().plot(kind='bar', ax=ax)
    st.pyplot(fig)

with col2:
    st.write("Spending by Category")
    fig2, ax2 = plt.subplots()
    df.groupby('Category')['Amount'].sum().plot(kind='pie',
                                                autopct='%1.1f%%',
                                                ax=ax2)
    st.pyplot(fig2)

# -------------------------------
# Day-wise Spending
# -------------------------------

st.subheader("📅 Day-wise Expense")

fig3, ax3 = plt.subplots()
sns.barplot(x='day', y='Amount', data=df, ax=ax3)
plt.xticks(rotation=45)
st.pyplot(fig3)

# -------------------------------
# Waste vs Useful Expenses
# -------------------------------

st.subheader("Waste Expense Distribution")

fig4, ax4 = plt.subplots()
df['Waste'].value_counts().plot(kind='pie',
                                labels=['Useful','Waste'],
                                autopct='%1.1f%%',
                                ax=ax4)
st.pyplot(fig4)

# -------------------------------
# Machine Learning Model
# -------------------------------

st.subheader("🤖 Waste Expense Prediction Model")

data = df.copy()

le_item = LabelEncoder()
le_cat = LabelEncoder()

data['Item'] = le_item.fit_transform(data['Item'])
data['Category'] = le_cat.fit_transform(data['Category'])

X = data[['Item','Amount','Category']]
y = data['Waste']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

st.success(f"Model Accuracy: {acc*100:.2f}%")

# -------------------------------
# User Input Prediction
# -------------------------------

st.subheader("🔮 Predict New Expense")

items = df['Item'].unique()
categories = df['Category'].unique()

item = st.selectbox("Select Item", items)
amount = st.number_input("Enter Amount", min_value=1)
category = st.selectbox("Select Category", categories)

if st.button("Predict Expense Type"):

    item_enc = le_item.transform([item])[0]
    cat_enc = le_cat.transform([category])[0]

    input_data = np.array([[item_enc, amount, cat_enc]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ This is likely a WASTE expense")
    else:
        st.success("✅ This is a USEFUL expense")

# -------------------------------
# Summary Statistics
# -------------------------------

st.subheader("📈 Expense Summary")

total = df['Amount'].sum()
waste = df[df['Waste']==1]['Amount'].sum()
useful = df[df['Waste']==0]['Amount'].sum()

st.metric("Total Expense", total)
st.metric("Waste Expense", waste)
st.metric("Useful Expense", useful)