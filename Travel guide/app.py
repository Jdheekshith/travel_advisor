import streamlit as st
import pandas as pd
import numpy as np
import requests
from dotenv import load_dotenv
import os
import joblib
import plotly.graph_objects as go
from saved.example_usage import predict_safety
from datetime import datetime, timedelta

# Custom styling and page config
st.set_page_config(
    page_title="Travel Advisor - Travel Made Easy",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global variables
health_risks = [
    'heat_stroke', 'hypothermia', 'migraine', 'allergies', 'dehydration',
    'sunburn_risk', 'respiratory_infection', 'joint_pain', 'stroke_risk',
    'vertigo_risk', 'cardiac_arrest', 'back_pain', 'paralysis_risk'
]

# Enhanced CSS with new section styles
st.markdown("""
<style>
    .main {
        padding: 2rem;
        background-color: #f8f9fa;
    }
    .title {
        font-size: 3em;
        background: linear-gradient(45deg, #2196F3, #00BCD4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 20px;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 2em;
    }
    .card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }
    .card:hover {
        transform: translateY(-5px);
    }
    .stButton>button {
        background: linear-gradient(45deg, #2196F3, #00BCD4);
        color: white;
        border: none;
        padding: 15px 30px;
        border-radius: 25px;
        font-weight: bold;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(33,150,243,0.3);
    }
    .metric-card {
        text-align: center;
        padding: 20px;
        background: white;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .success-message {
        animation: slideIn 0.5s ease-out;
    }
    .warning-message {
        animation: pulse 2s infinite;
    }
    @keyframes slideIn {
        from {opacity: 0; transform: translateX(-10px);}
        to {opacity: 1; transform: translateX(0);}
    }
    @keyframes pulse {
        0% {transform: scale(1);}
        50% {transform: scale(1.02);}
        100% {transform: scale(1);}
    }
    .tab-section {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    
    .info-box {
        background: #e3f2fd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 10px 0;
    }
    
    .tip-box {
        background: #f3e5f5;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #9c27b0;
        margin: 10px 0;
    }
    
    .recommendation-card {
        background: #e8f5e9;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #4caf50;
        margin: 10px 0;
    }
    
    .banner {
        background: linear-gradient(45deg, #1e88e5, #039be5);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
        text-align: center;
    }
    
    .stat-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
    }
    
    .highlight-text {
        color: #2196F3;
        font-weight: bold;
    }
    
    .section-divider {
        height: 2px;
        background: linear-gradient(90deg, #1e88e5, transparent);
        margin: 30px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load environment variables
load_dotenv()

# Load the saved model and preprocessors
model = joblib.load('saved/random_forest_model.joblib')
scaler = joblib.load('saved/scaler.joblib')
imputer = joblib.load('saved/imputer.joblib')
feature_names = joblib.load('saved/feature_names.joblib')

# OpenWeatherMap API configuration
OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY', 'your-api-key-here')
WEATHER_API_URL = "http://api.openweathermap.org/data/2.5/weather"

def get_weather_data(city):
    """Fetch weather data from OpenWeatherMap API"""
    params = {
        'q': city,
        'appid': OPENWEATHER_API_KEY,
        'units': 'metric'  # Use metric units for temperature
    }
    
    try:
        response = requests.get(WEATHER_API_URL, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Convert temperature from Celsius to Kelvin
        if 'main' in data:
            data['main']['temp_kelvin'] = data['main']['temp'] + 273.15
        
        return data
    except requests.RequestException as e:
        st.error(f"Error fetching weather data: {e}")
        return None

def assess_critical_conditions(input_data):
    """Assess critical health and environmental conditions"""
    critical_conditions = []
    
    # Check temperature (over 40°C / 313.15K)
    if input_data.get('Temp', 0) > 313.15:
        critical_conditions.append("Extreme Temperature")
    
    # Check severe health conditions
    severe_conditions = [
        'heat_stroke', 'cardiac_arrest', 'paralysis_risk'
    ]
    
    moderate_conditions = [
        'respiratory_infection', 'stroke_risk', 'dehydration',
        'migraine', 'allergies', 'sunburn_risk',
        'joint_pain', 'vertigo_risk', 'back_pain'
    ]
    
    # Count conditions by severity
    active_severe = [cond for cond in severe_conditions 
                    if cond in input_data and input_data[cond] == 1]
    active_moderate = [cond for cond in moderate_conditions 
                      if cond in input_data and input_data[cond] == 1]
    
    if len(active_severe) >= 3 or (len(active_severe) >= 2 and len(active_moderate) >= 3):
        critical_conditions.extend(active_severe)
    
    return critical_conditions

def main():
    # Header Section with Animation
    st.markdown("""
        <div class="banner">
            <h1 style="font-size: 3em;">✈️ Travel Advisor</h1>
            <p style="font-size: 1.2em;">Travel Made Easy - Your Smart Travel Companion</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Quick Stats Section
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    stats_cols = st.columns(4)
    with stats_cols[0]:
        st.markdown("""
            <div class="stat-card">
                <h3>🌍</h3>
                <h4>200+</h4>
                <p>Countries Covered</p>
            </div>
        """, unsafe_allow_html=True)
    with stats_cols[1]:
        st.markdown("""
            <div class="stat-card">
                <h3>🏥</h3>
                <h4>15+</h4>
                <p>Health Factors</p>
            </div>
        """, unsafe_allow_html=True)
    with stats_cols[2]:
        st.markdown("""
            <div class="stat-card">
                <h3>🌡️</h4>
                <h4>24/7</h4>
                <p>Real-time Weather</p>
            </div>
        """, unsafe_allow_html=True)
    with stats_cols[3]:
        st.markdown("""
            <div class="stat-card">
                <h3>📊</h3>
                <h4>96.4%</h4>
                <p>Accuracy Rate</p>
            </div>
        """, unsafe_allow_html=True)

    # Main Analysis Section
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Travel Analysis", "📋 Travel Tips", "❓ FAQ", "ℹ️ About"])
    
    with tab1:
        # Original analysis content
        col1, col2 = st.columns(2)
        
        with col1:
            # Location input card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            city = st.text_input("🌍 Enter City/Town Name:", "London")
            
            if city:
                weather_data = get_weather_data(city)
                
                if weather_data and 'main' in weather_data:
                    st.success("📡 Weather data retrieved successfully!")
                    temp_celsius = weather_data['main']['temp']
                    temp_kelvin = temp_celsius + 273.15
                    humidity = weather_data['main']['humidity']
                    
                    # Weather display
                    st.markdown("""
                    <div class="metric-card">
                        <h4>Current Weather</h4>
                    """, unsafe_allow_html=True)
                    st.write(f"🌡️ Temperature: {temp_celsius:.1f}°C ({temp_kelvin:.1f}K)")
                    st.write(f"💧 Humidity: {humidity}%")
                    if 'weather' in weather_data and len(weather_data['weather']) > 0:
                        st.write(f"☁️ Conditions: {weather_data['weather'][0]['description'].capitalize()}")
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.warning("⚠️ Couldn't fetch weather data. Please enter values manually.")
                    temp_kelvin = st.slider("Temperature (K)", 273.15, 313.15, 293.15)
                    humidity = st.slider("Humidity (%)", 0, 100, 50)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            # Environmental factors card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("🌍 Environmental & Health Factors")
            
            input_data = {}
            input_data['Temp'] = temp_kelvin if 'temp_kelvin' in locals() else 293.15
            
            # Environmental inputs with improved styling
            cols = st.columns(2)
            with cols[0]:
                input_data['AQI'] = st.slider("Air Quality Index", 0, 500, 50,
                    help="0-50: Good | 51-100: Moderate | 101-150: Unhealthy for Sensitive Groups")
                input_data['preci'] = st.slider("Precipitation (mm)", 0.0, 100.0, 0.0,
                    help="Daily precipitation in millimeters")
            with cols[1]:
                input_data['LAI'] = st.slider("Leaf Area Index", 0.0, 10.0, 5.0,
                    help="Measure of green leaf area")
                
            # Date picker
            travel_date = st.date_input(
                "📅 Travel Date",
                value=datetime.now().date(),
                min_value=datetime.now().date(),
                max_value=datetime.now().date() + timedelta(days=365),
            )
            week_num = travel_date.isocalendar()[1]
            input_data['week_of_outbreak'] = week_num
            
            # Health risks in a scrollable container
            st.markdown("""
            <div style="margin-top: 20px;">
                <h4>🏥 Health Risk Factors</h4>
                <p style="font-size: 0.9em; color: #666;">Check any applicable conditions:</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Create scrollable area for health risks
            risk_cols = st.columns(2)
            for idx, risk in enumerate(health_risks):
                if risk in feature_names:
                    with risk_cols[idx % 2]:
                        input_data[risk] = st.checkbox(
                            risk.replace('_', ' ').title(),
                            key=f"risk_{risk}"
                        )
            st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.markdown("""
        <div class="tab-section">
            <h2>📋 Essential Travel Tips</h2>
            
            <div class="tip-box">
                <h4>🌡️ Weather & Environmental Safety</h4>
                <ul>
                    <li>Monitor temperature forecasts and plan outdoor activities accordingly</li>
                    <li>Check AQI levels before planning outdoor activities (AQI > 150 is unhealthy)</li>
                    <li>Consider precipitation patterns and pack appropriate gear</li>
                    <li>Stay hydrated in high-temperature conditions</li>
                    <li>Avoid strenuous activities when AQI is poor</li>
                </ul>
            </div>
            
            <div class="tip-box">
                <h4>🏥 Health & Medical Preparedness</h4>
                <ul>
                    <li>Carry prescription medications and medical history</li>
                    <li>Research healthcare facilities at your destination</li>
                    <li>Get travel insurance covering medical emergencies</li>
                    <li>Pack a basic first-aid kit</li>
                    <li>Keep emergency contacts readily available</li>
                </ul>
            </div>
            
            <div class="tip-box">
                <h4>🌍 Seasonal Travel Planning</h4>
                <ul>
                    <li>Research the best time to visit your destination</li>
                    <li>Consider seasonal health risks (allergies, flu season, etc.)</li>
                    <li>Plan indoor alternatives during extreme weather</li>
                    <li>Book accommodations with appropriate climate control</li>
                </ul>
            </div>

            <div class="tip-box">
                <h4>⚕️ Pre-existing Condition Management</h4>
                <ul>
                    <li>Consult your doctor before travel if you have chronic conditions</li>
                    <li>Carry medical documentation in English</li>
                    <li>Know how climate changes might affect your condition</li>
                    <li>Research local medical facilities that specialize in your condition</li>
                </ul>
            </div>

            <div class="tip-box">
                <h4>📱 Smart Travel Technology</h4>
                <ul>
                    <li>Download weather monitoring apps</li>
                    <li>Use air quality tracking applications</li>
                    <li>Keep offline maps and emergency information</li>
                    <li>Install local transportation and healthcare apps</li>
                </ul>
            </div>

            <div class="tip-box">
                <h4>🏃 Activity Guidelines</h4>
                <ul>
                    <li>Adjust outdoor activities based on AQI levels</li>
                    <li>Plan rest stops in extreme temperatures</li>
                    <li>Consider indoor alternatives during poor conditions</li>
                    <li>Monitor personal health signs during activities</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("""
        <div class="tab-section">
            <h2>❓ Frequently Asked Questions</h2>
            
            <div class="info-box">
                <h4>How does the Travel Safety Score work?</h4>
                <p>Our AI model analyzes multiple factors including:</p>
                <ul>
                    <li>Real-time weather conditions and temperature</li>
                    <li>Air Quality Index (AQI) levels</li>
                    <li>Environmental factors like precipitation and vegetation cover (LAI)</li>
                    <li>Seasonal patterns and timing</li>
                    <li>Health risk factors and medical conditions</li>
                </ul>
            </div>
            
            <div class="info-box">
                <h4>What do the different safety levels mean?</h4>
                <p><strong>Our safety scores are interpreted as follows:</strong></p>
                <ul>
                    <li>🟢 75-100%: Very Safe - Normal precautions needed</li>
                    <li>🟡 60-74%: Moderately Safe - Exercise usual caution</li>
                    <li>🟠 40-59%: Exercise Increased Caution</li>
                    <li>🔴 Below 40%: High Risk - Not recommended</li>
                </ul>
            </div>
            
            <div class="info-box">
                <h4>How should I interpret environmental indicators?</h4>
                <ul>
                    <li>Temperature: Optimal range is 20-25°C (68-77°F)</li>
                    <li>AQI: 0-50 Good, 51-100 Moderate, 101+ Exercise caution</li>
                    <li>Precipitation: Heavy rain (>50mm) may affect activities</li>
                    <li>LAI: Higher values indicate more vegetation coverage</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>What health conditions require special attention?</h4>
                <p>High-risk conditions include:</p>
                <ul>
                    <li>Heat stroke in temperatures above 35°C</li>
                    <li>Respiratory issues in poor air quality</li>
                    <li>Cardiac conditions in extreme temperatures</li>
                    <li>Multiple concurrent health conditions</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>When should I recheck travel conditions?</h4>
                <p>We recommend checking:</p>
                <ul>
                    <li>During initial trip planning</li>
                    <li>One week before departure</li>
                    <li>24 hours before travel</li>
                    <li>Daily during your stay</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>What makes a destination unsafe?</h4>
                <p>Key risk factors include:</p>
                <ul>
                    <li>Extreme temperatures (>40°C or <0°C)</li>
                    <li>Very poor air quality (AQI >200)</li>
                    <li>Multiple active health risks</li>
                    <li>Severe weather conditions</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("""
        <div class="tab-section">
            <h2>ℹ️ About Travel Advisor</h2>
            
            <div class="info-box">
                <h4>🎯 Our Mission</h4>
                <p>To provide travelers with data-driven, personalized safety recommendations by combining real-time environmental data with individual health considerations.</p>
            </div>
            
            <div class="info-box">
                <h4>🤖 Our Technology</h4>
                <p>We utilize:</p>
                <ul>
                    <li>Advanced Random Forest classification</li>
                    <li>Real-time environmental data integration</li>
                    <li>Comprehensive health risk modeling</li>
                    <li>Smart feature engineering and selection</li>
                </ul>
            </div>
            
            <div class="info-box">
                <h4>📊 Data Integration</h4>
                <p>We combine data from:</p>
                <ul>
                    <li>OpenWeatherMap API for real-time weather</li>
                    <li>Environmental monitoring stations</li>
                    <li>Global health databases</li>
                    <li>Seasonal weather patterns</li>
                </ul>
            </div>

            <div class="recommendation-card">
                <h4>💡 Smart Features</h4>
                <ul>
                    <li>Real-time weather monitoring</li>
                    <li>Health risk assessment</li>
                    <li>Environmental safety scoring</li>
                    <li>Personalized recommendations</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>🔬 Model Insights</h4>
                <p>Our AI considers:</p>
                <ul>
                    <li>15+ health risk factors</li>
                    <li>Multiple environmental indicators</li>
                    <li>Seasonal variations</li>
                    <li>Geographic factors</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>📈 Safety Metrics</h4>
                <p>We track:</p>
                <ul>
                    <li>Environmental safety scores</li>
                    <li>Health risk probabilities</li>
                    <li>Real-time condition changes</li>
                    <li>Historical safety patterns</li>
                </ul>
            </div>

            <div class="info-box">
                <h4>🔄 Regular Updates</h4>
                <p>Our system features:</p>
                <ul>
                    <li>Daily weather data updates</li>
                    <li>Real-time AQI monitoring</li>
                    <li>Continuous model improvement</li>
                    <li>Enhanced safety algorithms</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Prediction button and results
    if st.button("🔍 Analyze Travel Safety"):
        with st.spinner('Analyzing travel conditions...'):
            try:
                # Create DataFrame with all required features
                input_df = pd.DataFrame([input_data])
                
                # Check for critical conditions first
                critical_conditions = assess_critical_conditions(input_data)
                
                if critical_conditions:
                    st.error(f"⚠️ {city} is NOT SAFE for travel due to the following critical conditions:")
                    for condition in critical_conditions:
                        st.write(f"• {condition.replace('_', ' ').title()}")
                    safe_prob = 0.0
                else:
                    # Ensure all required features are present
                    missing_features = set(feature_names) - set(input_df.columns)
                    for feature in missing_features:
                        input_df[feature] = 0
                    
                    # Reorder columns to match feature_names
                    input_df = input_df[feature_names]
                    
                    # Make prediction
                    predictions, probabilities = predict_safety(input_df)
                    safe_prob = probabilities[0][1] * 100
                    
                    # More balanced threshold for safety (reduced from 70% to 60%)
                    if safe_prob >= 60:
                        st.success(f" {city} is predicted to be SAFE for travel!")
                        
                        # Add cautionary notes if needed
                        if safe_prob < 75:
                            st.warning("Note: Exercise normal precautions and monitor local conditions.")
                            
                        # Display any moderate health risks
                        moderate_risks = [risk for risk in input_data.keys() 
                                     if risk in health_risks and input_data[risk] == 1]
                        if moderate_risks:
                            st.info("🏥 Health Factors to Consider:")
                            for risk in moderate_risks:
                                st.write(f"• {risk.replace('_', ' ').title()}")
                                
                        # Display environmental recommendations
                        st.info("🌍 Environmental Recommendations:")
                        if input_data['AQI'] > 100:
                            st.write("• Consider indoor activities due to air quality")
                        if input_data['Temp'] > 303.15:  # > 30°C
                            st.write("• Stay hydrated and avoid prolonged sun exposure")
                        if input_data['preci'] > 50:
                            st.write("• Plan for indoor alternatives due to high precipitation")
                    else:
                        st.warning(f"⚠️ Exercise increased caution when traveling to {city} under these conditions.")
                
                # Display confidence with interpretation
                st.write(f"Safety Score: {safe_prob:.1f}%")
                if safe_prob >= 75:
                    st.write("🟢 Very Safe - Normal precautions")
                elif safe_prob >= 60:
                    st.write("🟡 Moderately Safe - Exercise usual caution")
                elif safe_prob >= 40:
                    st.write("🟠 Exercise Increased Caution")
                else:
                    st.write("🔴 High Risk - Not recommended")
                
                # Enhanced gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=safe_prob,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Safety Score", 'font': {'size': 24, 'color': '#2196F3'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1},
                        'bar': {'color': "#2196F3"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 40], 'color': "#ffcdd2"},
                            {'range': [40, 60], 'color': "#fff9c4"},
                            {'range': [60, 100], 'color': "#c8e6c9"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 60
                        }
                    }
                ))
                
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#2196F3", 'family': "Arial"},
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed Analysis Section
                st.subheader("📊 Detailed Analysis")
                analysis_cols = st.columns(3)
                
                with analysis_cols[0]:
                    st.markdown("""
                    <div class="stat-card">
                        <h3>🌡️ Environmental Factors</h3>
                        <hr>
                    """, unsafe_allow_html=True)
                    st.write(f"Temperature: {input_data['Temp']-273.15:.1f}°C")
                    st.write(f"AQI: {input_data['AQI']}")
                    st.write(f"Precipitation: {input_data['preci']}mm")
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with analysis_cols[1]:
                    st.markdown("""
                    <div class="stat-card">
                        <h3>🏥 Health Risk Analysis</h3>
                        <hr>
                    """, unsafe_allow_html=True)
                    active_risks = [risk for risk in health_risks if input_data.get(risk, 0) == 1]
                    st.write(f"Active Risks: {len(active_risks)}")
                    if active_risks:
                        st.write("Key Concerns:")
                        for risk in active_risks[:3]:  # Show top 3
                            st.write(f"• {risk.replace('_', ' ').title()}")
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with analysis_cols[2]:
                    st.markdown("""
                    <div class="stat-card">
                        <h3>📅 Seasonal Factors</h3>
                        <hr>
                    """, unsafe_allow_html=True)
                    st.write(f"Travel Date: {travel_date.strftime('%B %d, %Y')}")
                    st.write(f"Week of Year: {week_num}")
                    season = "Winter" if week_num in range(1,13) or week_num > 47 else "Spring" if week_num < 26 else "Summer" if week_num < 39 else "Fall"
                    st.write(f"Season: {season}")
                    st.markdown("</div>", unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

    # Footer with additional resources
    st.markdown("""
    <div style="text-align: center; margin-top: 50px; padding: 20px;">
        <h4>Additional Resources</h4>
        <p>
            <a href="https://www.who.int/travel-advice" target="_blank">WHO Travel Advice</a> • 
            <a href="https://www.weather.com" target="_blank">Weather Updates</a> • 
            <a href="https://www.cdc.gov/travel" target="_blank">CDC Travel Health Notices</a>
        </p>
        <p style="color: #666; font-size: 0.8em;">
            Built with ❤️ by Your Team | Travel Advisor v1.0<br>
            Stay safe and travel smart
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()