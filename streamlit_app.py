
import streamlit as st
import joblib
import pandas as pd
from datetime import datetime

@st.cache_resource
def load_model(path='aqi_model.pkl'):
    return joblib.load(path)

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "Air quality is satisfactory, and air pollution poses little or no risk.", "🟢"
    elif aqi <= 100:
        return "Moderate", "Air quality is acceptable; however, for some pollutants there may be a moderate health concern for a very small number of people.", "🟡"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "Members of sensitive groups may experience health effects. The general public is not likely to be affected.", "🟠"
    elif aqi <= 200:
        return "Unhealthy", "Everyone may begin to experience health effects; members of sensitive groups may experience more serious health effects.", "🔴"
    elif aqi <= 300:
        return "Very Unhealthy", "Health alert: everyone may experience more serious health effects.", "🟣"
    else:
        return "Hazardous", "Health warnings of emergency conditions. The entire population is more likely to be affected.", "⚫"

model = load_model()

st.set_page_config(page_title='AQI Predictor', layout='wide', page_icon='🌬️')
st.title('🌬️ AQI Predictor')
st.markdown("Predict Air Quality Index (AQI) based on pollutant levels and location data.")

# Sidebar for model info
st.sidebar.header("Model Information")
st.sidebar.write("**Algorithm:** Random Forest Regressor")
st.sidebar.write("**Test RMSE:** 42.97")
st.sidebar.write("**Features:** Pollutant concentrations, location, and date")

# Main inputs
st.header("Input Parameters")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Location & Date")
    cities = ['Ahmedabad', 'Aizawl', 'Amaravati', 'Amritsar', 'Bengaluru', 'Bhopal', 'Brajrajnagar', 'Chandigarh', 'Chennai', 'Coimbatore', 'Delhi', 'Ernakulam', 'Gurugram', 'Guwahati', 'Hyderabad', 'Jaipur', 'Jorapokhar', 'Kochi', 'Kolkata', 'Lucknow', 'Mumbai', 'Patna', 'Shillong', 'Talcher', 'Thiruvananthapuram', 'Visakhapatnam']
    city = st.selectbox('City', cities, index=0)
    date = st.date_input('Date', value=datetime.today())

with col2:
    st.subheader("Pollutant Levels (μg/m³)")
    pm10 = st.number_input('PM10', min_value=0.0, value=50.0, step=0.1)
    pm25 = st.number_input('PM2.5', min_value=0.0, value=25.0, step=0.1)
    no = st.number_input('NO', min_value=0.0, value=0.0, step=0.1)
    no2 = st.number_input('NO2', min_value=0.0, value=20.0, step=0.1)
    nox = st.number_input('NOx', min_value=0.0, value=0.0, step=0.1)
    nh3 = st.number_input('NH3', min_value=0.0, value=0.0, step=0.1)
    co = st.number_input('CO', min_value=0.0, value=0.5, step=0.1)
    so2 = st.number_input('SO2', min_value=0.0, value=5.0, step=0.1)
    o3 = st.number_input('O3', min_value=0.0, value=0.0, step=0.1)
    benzene = st.number_input('Benzene', min_value=0.0, value=0.0, step=0.1)
    toluene = st.number_input('Toluene', min_value=0.0, value=0.0, step=0.1)

if st.button('🔮 Predict AQI', type='primary'):
    # Prepare data
    data = {
        'PM2.5': pm25,
        'PM10': pm10,
        'NO': no,
        'NO2': no2,
        'NOx': nox,
        'NH3': nh3,
        'CO': co,
        'SO2': so2,
        'O3': o3,
        'Benzene': benzene,
        'Toluene': toluene,
        'Year': date.year,
        'Month': date.month,
        'Day': date.day,
        'Day_of_week': date.weekday()
    }
    
    # Add city encoding
    city_cols = ['City_Aizawl', 'City_Amaravati', 'City_Amritsar', 'City_Bengaluru', 'City_Bhopal', 'City_Brajrajnagar', 'City_Chandigarh', 'City_Chennai', 'City_Coimbatore', 'City_Delhi', 'City_Ernakulam', 'City_Gurugram', 'City_Guwahati', 'City_Hyderabad', 'City_Jaipur', 'City_Jorapokhar', 'City_Kochi', 'City_Kolkata', 'City_Lucknow', 'City_Mumbai', 'City_Patna', 'City_Shillong', 'City_Talcher', 'City_Thiruvananthapuram', 'City_Visakhapatnam']
    for col in city_cols:
        data[col] = 0
    if city != 'Ahmedabad':
        data[f'City_{city}'] = 1
    
    # Create DataFrame
    df = pd.DataFrame([data])
    
    pred = model.predict(df)
    aqi_value = pred[0]
    
    # Get category and alert
    category, description, emoji = get_aqi_category(aqi_value)
    
    # Display results
    st.header("Prediction Results")
    
    col_result1, col_result2 = st.columns(2)
    
    with col_result1:
        st.metric(label="Predicted AQI", value=f"{aqi_value:.1f}")
        st.write(f"**Category:** {emoji} {category}")
    
    with col_result2:
        if category in ["Good", "Moderate"]:
            st.success("✅ Air Quality Alert: " + description)
        elif category == "Unhealthy for Sensitive Groups":
            st.warning("⚠️ Air Quality Alert: " + description)
        else:
            st.error("🚨 Air Quality Alert: " + description)
    
    st.info("💡 **Health Recommendation:** " + description)
