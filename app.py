import os
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import numpy as np

# =========================================================
# VISUALIZATION LIBRARIES
# =========================================================
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# SKLEARN
# =========================================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# MODELS
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Interactive ML Pipeline",
    page_icon="🚀",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1,h2,h3,h4,h5 {
    color: white;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #1F2937;
    border-radius: 12px;
    padding: 12px;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================
st.markdown("""
# 🚀 End-to-End Interactive Machine Learning Pipeline
### Directly Connected With Uploaded Dataset
---
""")

# =========================================================
# LOAD CSV/XLSX DIRECTLY
# =========================================================

# DIRECT FILE PATH
FILE_PATH = "online_course_recommendation.xlsx"

@st.cache_data
def load_data():

    if FILE_PATH.endswith(".csv"):
        df = pd.read_csv(FILE_PATH)

    else:
        df = pd.read_excel(FILE_PATH)

    return df

df = load_data()

original_df = df.copy()

# =========================================================
# DATA PREPROCESSING
# =========================================================
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

# =========================================================
# TABS
# =========================================================
tabs = st.tabs([
    "📥 Data Collection",
    "🧹 Data Cleaning",
    "📊 EDA",
    "📈 Visualization",
    "🌌 3D Visualization",
    "📐 Statistical Operations",
    "🧠 Feature Engineering",
    "⚙️ Model Building",
    "🏆 Model Selection",
    "🎯 Final Prediction",
    "🙏 Thank You"
])

# =========================================================
# TAB 1 — DATA COLLECTION
# =========================================================
with tabs[0]:

    st.header("📥 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    st.write("## Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.write("## Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Datatype": df.dtypes.astype(str),
        "Null Values": df.isnull().sum().values
    })

    st.dataframe(info_df)

# =========================================================
# TAB 2 — DATA CLEANING
# =========================================================
with tabs[1]:

    st.header("🧹 Data Cleaning")

    before_rows = df.shape[0]

    duplicates = df.duplicated().sum()

    df.drop_duplicates(inplace=True)

    # HANDLE MISSING VALUES
    num_imputer = SimpleImputer(strategy="mean")
    cat_imputer = SimpleImputer(strategy="most_frequent")

    if len(numeric_cols) > 0:
        df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    if len(categorical_cols) > 0:
        df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

    after_rows = df.shape[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows Before", before_rows)
    c2.metric("Rows After", after_rows)
    c3.metric("Duplicates Removed", duplicates)

    st.success("✅ Data Cleaning Completed")

    st.dataframe(df.head())

# =========================================================
# TAB 3 — EDA
# =========================================================
with tabs[2]:

    st.header("📊 Exploratory Data Analysis")

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(include="all"))

    # =====================================================
    # NULL VALUES
    # =====================================================
    st.subheader("Missing Value Heatmap")

    fig = px.imshow(
        df.isnull(),
        aspect="auto",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # CORRELATION MATRIX
    # =====================================================
    st.subheader("Correlation Matrix")

    corr = df.select_dtypes(include=np.number).corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Viridis"
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 4 — VISUALIZATION
# =========================================================
with tabs[3]:

    st.header("📈 Interactive Data Visualization")

    # =====================================================
    # HISTOGRAM
    # =====================================================
    st.subheader("Histogram")

    hist_col = st.selectbox(
        "Select Numeric Column",
        numeric_cols
    )

    fig = px.histogram(
        df,
        x=hist_col,
        nbins=30,
        title=f"Distribution of {hist_col}"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # BOXPLOT
    # =====================================================
    st.subheader("Box Plot")

    box_col = st.selectbox(
        "Select Boxplot Column",
        numeric_cols,
        key="box"
    )

    fig = px.box(
        df,
        y=box_col,
        title=f"Boxplot of {box_col}"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # SCATTER PLOT
    # =====================================================
    st.subheader("Scatter Plot")

    x_axis = st.selectbox(
        "Select X Axis",
        numeric_cols,
        key="x"
    )

    y_axis = st.selectbox(
        "Select Y Axis",
        numeric_cols,
        key="y"
    )

    fig = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        color=y_axis,
        size=y_axis,
        hover_data=df.columns
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
# BAR CHART
# =====================================================
if len(categorical_cols) > 0:

    st.subheader("Bar Chart")

    cat_col = st.selectbox(
        "Select Categorical Column",
        categorical_cols
    )

    # CREATE COUNT DATAFRAME
    bar_df = df[cat_col].value_counts().reset_index()

    # RENAME COLUMNS
    bar_df.columns = [cat_col, "count"]

    # PLOT
    fig = px.bar(
        bar_df,
        x=cat_col,
        y="count",
        color="count",
        title=f"{cat_col} Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 5 — 3D VISUALIZATION
# =========================================================
with tabs[4]:

    st.header("🌌 3D Visualization")

    if len(numeric_cols) >= 3:

        x_3d = st.selectbox(
            "3D X Axis",
            numeric_cols,
            key="3dx"
        )

        y_3d = st.selectbox(
            "3D Y Axis",
            numeric_cols,
            key="3dy"
        )

        z_3d = st.selectbox(
            "3D Z Axis",
            numeric_cols,
            key="3dz"
        )

        color_3d = st.selectbox(
            "Color Axis",
            numeric_cols,
            key="3dc"
        )

        fig = px.scatter_3d(
            df,
            x=x_3d,
            y=y_3d,
            z=z_3d,
            color=color_3d,
            size=color_3d,
            opacity=0.8,
            hover_data=df.columns
        )

        st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 6 — STATISTICAL OPERATIONS
# =========================================================
with tabs[5]:

    st.header("📐 Statistical Operations")

    stats_df = pd.DataFrame({
        "Mean": df[numeric_cols].mean(),
        "Median": df[numeric_cols].median(),
        "Std": df[numeric_cols].std(),
        "Variance": df[numeric_cols].var(),
        "Minimum": df[numeric_cols].min(),
        "Maximum": df[numeric_cols].max(),
        "Skewness": df[numeric_cols].skew(),
        "Kurtosis": df[numeric_cols].kurt()
    })

    st.dataframe(stats_df)

# =========================================================
# TAB 7 — FEATURE ENGINEERING
# =========================================================
with tabs[6]:

    st.header("🧠 Feature Engineering")

    df_fe = df.copy()

    label_encoders = {}

    for col in categorical_cols:

        le = LabelEncoder()

        df_fe[col] = le.fit_transform(
            df_fe[col].astype(str)
        )

        label_encoders[col] = le

    st.success("✅ Label Encoding Completed")

    # =====================================================
    # SCALING
    # =====================================================
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(df_fe)

    scaled_df = pd.DataFrame(
        scaled_data,
        columns=df_fe.columns
    )

    st.write("## Scaled Dataset")

    st.dataframe(scaled_df.head())

# =========================================================
# TAB 8 — MODEL BUILDING
# =========================================================
with tabs[7]:

    st.header("⚙️ Model Building")

    model_df = df.copy()

    # =====================================================
    # REMOVE HIGH CARDINALITY COLUMNS
    # =====================================================
    remove_cols = []

    for col in model_df.columns:

        unique_values = model_df[col].nunique()

        # REMOVE ID/TEXT HEAVY COLUMNS
        if unique_values > 100:
            remove_cols.append(col)

    st.warning(f"Removed High Cardinality Columns: {remove_cols}")

    model_df.drop(columns=remove_cols, inplace=True)

    # =====================================================
    # ENCODE CATEGORICAL COLUMNS
    # =====================================================
    categorical_cols_model = model_df.select_dtypes(
        exclude=np.number
    ).columns

    for col in categorical_cols_model:

        le = LabelEncoder()

        model_df[col] = le.fit_transform(
            model_df[col].astype(str)
        )

    # =====================================================
    # TARGET COLUMN
    # =====================================================
    target_column = st.selectbox(
        "🎯 Select Target Column",
        model_df.columns
    )

    X = model_df.drop(columns=[target_column])
    y = model_df[target_column]

    # =====================================================
    # TARGET SAFETY
    # =====================================================
    if y.dtype == "float64":
        y = y.astype(int)

    # =====================================================
    # FEATURE SCALING
    # =====================================================
    scaler = StandardScaler()

    # SAVE COLUMN NAMES
    X_columns = X.columns

    # SCALE
    X = scaler.fit_transform(X)

    # CONVERT BACK TO DATAFRAME
    X = pd.DataFrame(
        X,
        columns=X_columns
    )

    # =====================================================
    # TRAIN TEST SPLIT
    # =====================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # =====================================================
    # LIGHTWEIGHT MODELS
    # =====================================================
    models = {

        "Decision Tree":
            DecisionTreeClassifier(max_depth=10),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=50,
                max_depth=10
            ),

        "KNN":
            KNeighborsClassifier(n_neighbors=5)
    }

    # =====================================================
    # TRAIN MODELS
    # =====================================================
    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy
        })

    results_df = pd.DataFrame(results)

    st.dataframe(results_df)

    # =====================================================
    # VISUALIZATION
    # =====================================================
    fig = px.bar(
        results_df,
        x="Model",
        y="Accuracy",
        color="Accuracy",
        text="Accuracy"
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 9 — MODEL SELECTION
# =========================================================
with tabs[8]:

    st.header("🏆 Model Selection")

    best_model = results_df.sort_values(
        by="Accuracy",
        ascending=False
    ).iloc[0]

    st.success(
        f"✅ Best Model : {best_model['Model']}"
    )

    st.metric(
        "Best Accuracy",
        round(best_model["Accuracy"] * 100, 2)
    )

    st.balloons()

# =========================================================
# TAB 10 — FINAL PREDICTION
# =========================================================
with tabs[9]:

    st.header("🎯 Final Prediction")

    selected_model_name = st.selectbox(
        "Select Prediction Model",
        list(models.keys())
    )

    final_model = models[selected_model_name]

    final_model.fit(X_train, y_train)

    input_data = {}

    st.write("## Enter Input Values")

    for col in X.columns:

        input_data[col] = st.number_input(
            f"{col}",
            value=float(X[col].mean())
        )

    input_df = pd.DataFrame([input_data])

    if st.button("Predict"):

        prediction = final_model.predict(input_df)

        st.success(
            f"🎯 Prediction Result : {prediction[0]}"
        )

# =========================================================
# TAB 11 — THANK YOU
# =========================================================
with tabs[10]:

    st.markdown("""
    # 🙏 THANK YOU
    
    ## Complete ML Pipeline Successfully Executed by Vipul Dhange
    
    ---
    
    ### Included Modules:
    
    ✅ EDA  
    ✅ Data Cleaning  
    ✅ Statistical Operations  
    ✅ Data Visualization  
    ✅ 3D Visualization  
    ✅ Feature Engineering  
    ✅ Model Building  
    ✅ Model Comparison  
    ✅ Final Prediction  
    
    ---
    
    ## Technologies Used
    
    - Streamlit
    - Scikit-Learn
    - Plotly
    - Pandas
    - NumPy
    
    ---
    
    # 🚀 END-TO-END INTERACTIVE AI DASHBOARD
    """)
