import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import os

# Page config
st.set_page_config(page_title="Laptop Price Dashboard", layout="centered")

# Load logo
logo_path = os.path.join("assets", "logo.png")
if os.path.exists(logo_path):
    st.image(logo_path, width=150)

st.title("💻 Laptop Price Dashboard")

# Load data
@st.cache_data
def load_data():
    csv_path = os.path.join("data", "laptop_prices.csv")
    return pd.read_csv(csv_path, encoding='ISO-8859-1')

df = load_data()

# Minimal cleaning
df.dropna(inplace=True)
df.columns = df.columns.str.strip()
df['Touchscreen'] = df['Touchscreen'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)
df['IPSpanel'] = df['IPSpanel'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)

# Remove outliers
df = df[(df['Price_euros'] > df['Price_euros'].quantile(0.01)) &
        (df['Price_euros'] < df['Price_euros'].quantile(0.99))]

# Train model
def train_model(df):
    df_encoded = pd.get_dummies(df.drop(['Product'], axis=1), drop_first=True)
    X = df_encoded.drop('Price_euros', axis=1)
    y = df_encoded['Price_euros']
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X, y)
    return model, X.columns.tolist()

model, model_columns = train_model(df)

def predict_price(model, sample):
    return model.predict(sample)[0]

# Price Analysis
st.markdown("## 📊 Price Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("💰 Price Distribution")
    fig1, ax1 = plt.subplots()
    ax1.hist(df['Price_euros'], bins=30, color='skyblue', edgecolor='black')
    ax1.set_xlabel("Price (€)")
    ax1.set_ylabel("Count")
    st.pyplot(fig1)

with col2:
    st.subheader("🏷️ Average Price by Brand")
    avg_price = df.groupby('Company')['Price_euros'].mean().sort_values(ascending=False)
    st.bar_chart(avg_price)

st.subheader("⚙️ Price vs RAM")
fig2, ax2 = plt.subplots()
ax2.scatter(df['Ram'], df['Price_euros'], color='green')
ax2.set_xlabel("RAM (GB)")
ax2.set_ylabel("Price (€)")
st.pyplot(fig2)

st.subheader("🔟 Top 10 Most Expensive Laptops")
top10 = df.sort_values(by='Price_euros', ascending=False).head(10)
st.dataframe(top10[['Company', 'Product', 'Price_euros']])

# Feature correlation
st.subheader("📈 Numeric Feature Correlation with Price")
corr = df.corr(numeric_only=True)['Price_euros'].sort_values(ascending=False)
st.dataframe(corr)

# Prediction Form
st.markdown("## 🔮 Predict Laptop Price")

with st.form("predict_form", clear_on_submit=False):
    brand = st.selectbox("Brand", sorted(df['Company'].unique()))
    laptop_type = st.selectbox("Type", sorted(df['TypeName'].unique()))
    ram = st.selectbox("RAM (GB)", sorted(df['Ram'].unique()))
    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
    touchscreen = st.selectbox("Touchscreen", ["Yes", "No"])
    ips = st.selectbox("IPS Display", ["Yes", "No"])
    screen_size = st.slider("Screen Size (inches)", min_value=10.0, max_value=18.0, value=15.6, step=0.1)
    resolution = st.selectbox("Screen Resolution", sorted(df['Screen'].unique()))
    cpu_model = st.selectbox("CPU Model", sorted(df['CPU_model'].unique()))
    gpu_model = st.selectbox("GPU Model", sorted(df['GPU_model'].unique()))
    os_type = st.selectbox("Operating System", sorted(df['OS'].unique()))
    hdd = st.selectbox("Primary Storage (GB)", sorted(df['PrimaryStorage'].unique()))
    ssd = st.selectbox("Secondary Storage (GB)", sorted(df['SecondaryStorage'].unique()))

    submitted = st.form_submit_button("💰 Predict Price")

# Euro to INR
eur_to_inr = 104.20

if submitted:
    sample_dict = {
        'Company': brand,
        'TypeName': laptop_type,
        'Ram': ram,
        'Weight': weight,
        'Touchscreen': 1 if touchscreen=="Yes" else 0,
        'IPSpanel': 1 if ips=="Yes" else 0,
        'Inches': screen_size,
        'Screen': resolution,
        'CPU_model': cpu_model,
        'GPU_model': gpu_model,
        'OS': os_type,
        'PrimaryStorage': hdd,
        'SecondaryStorage': ssd
    }

    sample_df = pd.DataFrame([sample_dict])
    sample_encoded = pd.get_dummies(sample_df)
    sample_encoded = sample_encoded.reindex(columns=model_columns, fill_value=0)

    try:
        predicted_price_eur = predict_price(model, sample_encoded)
        predicted_price_inr = max(0, predicted_price_eur * eur_to_inr)
        st.markdown(f"### ✅ Predicted Price of Laptop: ₹ {int(predicted_price_inr):,}")
        st.caption(f"*Based on current conversion rate: €1 = ₹{eur_to_inr}*")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
