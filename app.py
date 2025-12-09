import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Loading and Cleaning Dataset

s = pd.read_csv("/Users/hannah9142son/anaconda_projects/db/social_media_usage.csv")

def clean_sm(x):
    return np.where(x == 1, 1, 0)

# Target variable (1 = LinkedIn user, 0 = non-user)
sm_li = clean_sm(s["web1h"])

# Income (low to high is 1-9)
income = s["income"].where(s["income"].between(1,9), np.nan)

# Education (low to high is 1-8)
education = s["educ2"].where(s["educ2"].between(1, 8), np.nan)

# Parent (1 = parent, 0 = non-parent)
parent = clean_sm(s["par"])

# Married (1 = married, 0 = not married)
marital = s["marital"].where(s["marital"].between(1, 6), np.nan)
married = np.where(marital == 1,1,0)

# Female (1 = female)
gender = s["gender"].where(s["gender"].between(1, 3), np.nan)
female = np.where(gender == 2,1,0)

# Age (in years)
age = s["age"].where(s["age"] <= 97, np.nan)

ss = pd.DataFrame({
    "sm_li": sm_li,
    "income": income,
    "education": education,
    "parent": parent,
    "married": married,
    "female": female,
    "age": age
}).dropna()


# Creating target vector y
y = ss["sm_li"]
# Creating feature set x
x = ss[["income", "education", "parent", "married", "female", "age"]]

# Splitting Data into Train/Test
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# Training model
model = LogisticRegression(class_weight = "balanced", 
                               solver = "liblinear", 
                               max_iter = 1000)
model.fit(x_train, y_train)


# Streamlit App

st.title("LinkedIn User Predictor")
st.write("Use the sidebar to input respondent information. The model will predict whether the person is a LinkedIn user and give the probability.")

# Entering inputs for sidebar
with st.sidebar:
    st.header("Respondent Information")

    inc = st.slider("Income level (1 = lowest, 9 = highest)",
                    min_value = 1,
                    max_value = 9,
                    value = 5)
    
    educ = st.slider("Education level (1 = lowest, 8 = highest)",
                     min_value = 1,
                     max_value = 8,
                     value = 4)
    
    parent_label = st.selectbox("Parent?", ["No", "Yes"])
    par = 1 if parent_label == "Yes" else 0

    married_label = st.selectbox("Married?", ["No", "Yes"])
    mar = 1 if married_label == "Yes" else 0

    gender_label = st.selectbox("Gender", ["Male", "Female"])
    fem = 1 if gender_label == "Female" else 0

    age_input = st.slider("Age",
                          min_value = 18,
                          max_value = 97,
                          value = 40)

# Creating a DF for prediction
respondent = pd.DataFrame({
    "income": [inc],
    "education": [educ],
    "parent": [par],
    "married": [mar],
    "female": [fem],
    "age": [age_input]
})

# Creating prediction
if st.button("Click to predict if LinkedIn user"):
    prob = model.predict_proba(respondent)[0,1]
    pred = model.predict(respondent)[0]

    st.subheader("Prediction Results:")
    st.write(f"Probability of being a LinkedIn user: {prob:.3f}")

    if pred == 1:
        st.success("This respondent is predicted to be a LinkedIn user.")
    else:
        st.warning("This respondent is predicted to be a non-user.")

# Visualizing Respondent vs Average LinkedIn User
import altair as alt

# Calculating means from actual dataset, building comparison dataframe,
# melting df to long format, and creating a comparison barchart

if st.button("Show Comparison Chart"):
    avg_income = round(ss[ss["sm_li"] == 1]["income"].mean())
    avg_educ = round(ss[ss["sm_li"] == 1]["education"].mean())
    avg_age = round(ss[ss["sm_li"] == 1]["age"].mean())

    compare_df = pd.DataFrame({
        "Attribute": ["Age", "Education", "Income"],
        "Respondent": [age_input, educ, inc],
        "Average LinkedIn User": [avg_age, avg_educ, avg_income]
    })

    melted = compare_df.melt(
        id_vars="Attribute",
        value_vars=["Respondent", "Average LinkedIn User"],
        var_name="Group",
        value_name="Value"
    )

    bar = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Attribute:N", title="Attribute",axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title="Value"),
            color=alt.Color("Group:N", scale=alt.Scale(range=["#4c78a8", "#72b7b2"])),
            xOffset="Group:N"   # THIS makes bars side-by-side rather than stacked
        )
        .properties(
            width=350,
            height=300,
            title="Respondent vs. Average LinkedIn User"
        )
    )

    labels = (
        alt.Chart(melted)
        .mark_text(dy=-5, size=12)
        .encode(
            x=alt.X("Attribute:N"),
            y=alt.Y("Value:Q"),
            text=alt.Text("Value:Q"),
            color=alt.value("black"),
            xOffset="Group:N"
        )
    )

    final_chart = bar + labels

    st.altair_chart(final_chart, use_container_width=True)

    
    




