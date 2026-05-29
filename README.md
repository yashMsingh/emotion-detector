# EmotionSync - Tweet Emotion Detector

EmotionSync is a Streamlit-based Web Application that analyzes text (e.g., tweets) and detects up to 13 distinct emotions. It uses the Hugging Face `DistilBERT` model to generate contextual text embeddings and a trained Multi-Layer Perceptron (MLP) classifier for final emotion prediction.

## Features
- **Real-Time Prediction**: Instantly predicts 13 emotions: Happiness, Love, Anger, Sadness, Fear, Surprise, Disgust, Shame, Guilt, Desire, Pride, Excitement, and Neutral.
- **Deep Learning Embeddings**: Leverages `distilbert-base-uncased` via PyTorch and Transformers to understand contextual nuance in text.
- **Text Cleansing**: Automatically processes emojis, punctuation, and casing to standardize model inputs.
- **Interactive UI**: A sleek, user-friendly interface built with Streamlit, complete with dynamic color mappings and emojis tailored to the detected emotion.

## Project Structure
```text
emotion_detection_tweets/
├── app.py                   # Streamlit Frontend and Inference logic
├── src/                     # Source codes for preprocessing, training and predicting
├── models/                  # Saved models (.pkl files for MLP, Scaler, LabelEncoder)
├── notebooks/               # Jupyter Notebooks used for EDA and experimentation
├── .env                     # Environment variables
└── requirement.txt          # Python dependencies
```

## Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Embeddings**: [HuggingFace Transformers](https://huggingface.co/docs/transformers/index) (DistilBERT), PyTorch
- **Machine Learning**: Scikit-Learn (MLP Classifier, StandardScaler, LabelEncoder)
- **Data Manipulation**: Pandas, NumPy
- **NLP Utilities**: regex (`re`), `emoji` module

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yashMsingh/emotion-detector.git
   cd emotion-detector
   ```

2. **Set up a Virtual Environment (Optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Mac/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirement.txt
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```
   The app will automatically download the DistilBERT initial weights on the first run. Please allow 2-10 minutes for this process.

## Usage
Simply type in a tweet or any piece of text into the text area on the web app and click **Analyze Emotion**. The application will return the most dominant emotion detected, along with an associated color-coded UI and emoji.
