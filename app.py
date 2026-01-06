import streamlit as st
import os

# Import our custom modules
from src.preprocessor import TextPreprocessor
from src.models.naive_bayes import NaiveBayesModel
from src.models.logistic_reg import LogisticRegressionModel
from src.models.svm_model import SVMModel

# --- Configuration ---
DATA_FILE = os.path.join("data", "spam.csv")
st.set_page_config(page_title="Modular Spam Detector", layout="wide")

# --- 1. Initialization & Training ---
@st.cache_resource
def initialize_system():
    # A. Setup Data Processor
    if not os.path.exists(DATA_FILE):
        return None, "Data file not found. Please put 'spam.csv' in the 'data' folder."
    
    processor = TextPreprocessor(DATA_FILE)
    success, message = processor.load_and_process()
    
    if not success:
        return None, message

    # B. Initialize Models
    models = [
        NaiveBayesModel(),
        LogisticRegressionModel(),
        SVMModel()
    ]

    # C. Train Models
    # We loop through our model objects and train them one by one
    for model in models:
        model.train(
            processor.X_train, 
            processor.y_train, 
            processor.X_test, 
            processor.y_test
        )
    
    return processor, models

# --- 2. The User Interface ---

st.title("🤖 AI Tribunal: Spam Detection")
st.markdown("### Modular Architecture Edition (TF-IDF)")
st.markdown("Three independent models analyzing your text using distinct algorithms.")

# Initialize
system_output = initialize_system()

if system_output[0] is None:
    st.error(f"System Error: {system_output[1]}")
else:
    processor, models = system_output

    # Sidebar: System Health
    st.sidebar.header("System Status")
    st.sidebar.success("✅ Data Loaded")
    st.sidebar.success("✅ TF-IDF Vectorizer Ready")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Performance")
    for model in models:
        st.sidebar.write(f"**{model.name}**: {model.accuracy:.2%}")

    # Main Input Area
    st.subheader("Input Message")
    input_sms = st.text_area("Paste SMS below:", height=100, placeholder="Type message here...")
    
    analyze_btn = st.button("⚖️ Ask the Tribunal", type="primary", use_container_width=True)
    
    if analyze_btn and input_sms.strip():
        # 1. Transform Input using our Preprocessor module
        transformed_text = processor.transform_text(input_sms)
        
        st.markdown("### 🏛️ The Verdicts")
        cols = st.columns(3)
        
        spam_votes = 0
        
        # 2. Get predictions from each model module
        for i, model in enumerate(models):
            prediction, probability = model.predict(transformed_text)
            
            with cols[i]:
                # Logic for display
                if prediction == 1:
                    verdict = "SPAM"
                    conf_score = probability[1]
                    color = "red"
                    spam_votes += 1
                else:
                    verdict = "HAM (Safe)"
                    conf_score = probability[0]
                    color = "green"
                
                # HTML Card UI
                st.markdown(f"""
                <div style="
                    border: 1px solid #ddd;
                    border-radius: 10px;
                    padding: 20px;
                    text-align: center;
                    background-color: #f9f9f9;
                    box-shadow: 2px 2px 10px rgba(0,0,0,0.05);">
                    <h4 style="margin:0; color: #555;">{model.name}</h4>
                    <h2 style="color: {color}; margin: 15px 0;">{verdict}</h2>
                    <div style="background-color: #eee; border-radius: 5px; padding: 5px;">
                        <small>Confidence</small><br>
                        <strong>{conf_score:.1%}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # 3. Final Consensus
        st.markdown("---")
        if spam_votes >= 2:
            st.error(f"🚨 **Final Consensus: SPAM DETECTED** ({spam_votes}/3 models agree)")
        else:
            st.success(f"✅ **Final Consensus: MESSAGE SAFE** ({3-spam_votes}/3 models agree)")
            
    elif analyze_btn:
        st.warning("Please enter some text to analyze.")