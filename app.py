import streamlit as st
import joblib
import torch
from transformers import AutoTokenizer, AutoModel
import re
import emoji

# --- PAGE CONFIG ---
st.set_page_config(page_title="EmotionSync", page_icon="emotions", layout="centered")


st.markdown("""
<style>
    .main {background: linear-gradient(to right, #fef3c7, #dbeafe); padding: 20px; border-radius: 15px;}
    .title {font-size: 3.5rem; color: #1e40af; text-align: center; font-weight: bold; text-shadow: 2px 2px 4px rgba(0,0,0,0.1);}
    .subtitle {font-size: 1.3rem; color: #1e40af; text-align: center; margin-bottom: 30px;}
    .input-box {border: 3px solid #1e40af; border-radius: 15px; padding: 10px; background: white;}
    .predict-btn {background: #f59e0b; color: white; font-weight: bold; border-radius: 12px; padding: 10px;}
    .result-box {padding: 20px; border-radius: 15px; text-align: center; font-size: 1.4rem; margin: 20px 0;}
    .emoji-big {font-size: 3.5rem; margin: 10px;}
    .footer {text-align: center; color: #1e40af; margin-top: 50px; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

# --- TEXT CLEANING ---
def clean_text(text):
    text = text.lower()
    text = emoji.demojize(text)
    text = re.sub(r'[^\w\s:]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    with st.spinner("**Loading EmotionSync AI... (First time: 2–10 mins)**"):
        model = joblib.load("models/model_mlp_dropout.pkl")
        scaler = joblib.load("models/scaler.pkl")
        label_encoder = joblib.load("models/label_encoder.pkl")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        bert_model = AutoModel.from_pretrained("distilbert-base-uncased", torch_dtype=torch.float32)
        bert_model.eval()
    st.success("**EmotionSync AI is ready!**")
    return model, scaler, label_encoder, tokenizer, bert_model

model, scaler, label_encoder, tokenizer, bert_model = load_models()

# --- PREDICTION ---
def predict_emotion(text):
    text = clean_text(text)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    embedding = scaler.transform(embedding)
    pred = model.predict(embedding)[0]
    return label_encoder.inverse_transform([pred])[0]

# --- EMOJI & COLOR MAP ---
emotion_data = {
    "happiness": ("joy", "#10b981", "HAPPINESS"),
    "love": ("heart_eyes", "#f43f5e", "LOVE"),
    "anger": ("angry", "#ef4444", "ANGER"),
    "sadness": ("disappointed", "#6366f1", "SADNESS"),
    "fear": ("scream", "#8b5cf6", "FEAR"),
    "surprise": ("astonished", "#f59e0b", "SURPRISE"),
    "disgust": ("nauseated_face", "#84cc16", "DISGUST"),
    "shame": ("confounded", "#ec4899", "SHAME"),
    "guilt": ("pensive", "#8b5cf6", "GUILT"),
    "desire": ("smirk", "#f97316", "DESIRE"),
    "pride": ("smiley", "#facc15", "PRIDE"),
    "excitement": ("star-struck", "#f97316", "EXCITEMENT"),
    "neutral": ("neutral_face", "#6b7280", "NEUTRAL")
}

# --- UI ---
st.markdown("<h1 class='title'>EmotionSync</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Detect 13 emotions from your tweets instantly!</p>", unsafe_allow_html=True)

user_input = st.text_area(
    "",
    height=120,
    placeholder="Type your tweet here... e.g., I am so happy today!",
    label_visibility="collapsed",
    key="input"
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("**Analyze Emotion**", use_container_width=True, key="predict"):
        if user_input.strip():
            with st.spinner("Thinking..."):
                emotion = predict_emotion(user_input)
                emoji_code, color, label = emotion_data.get(emotion, emotion_data["neutral"])
                
                st.markdown(f"""
                <div class='result-box' style='background-color: {color}; color: white;'>
                    <div class='emoji-big'>{emoji_code}</div>
                    <h2>{label}</h2>
                    <p><i>"{user_input}"</i></p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text!")

# --- FOOTER ---
st.markdown(f"<p class='footer'>© 2025 Yashkumar Singh | VIIT Pune | Roll: 372014</p>", unsafe_allow_html=True)