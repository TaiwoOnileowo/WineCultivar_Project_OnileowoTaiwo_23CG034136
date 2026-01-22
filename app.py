from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model and preprocessing objects
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')
config = joblib.load('model/model_config.pkl')

# Get feature names and cultivar names
feature_names = config['feature_names']
cultivar_names = config['cultivar_names']

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html', 
                         feature_names=feature_names,
                         cultivar_names=cultivar_names)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get data from form
        features = []
        for feature in feature_names:
            value = float(request.form[feature.replace('/', '_')])
            features.append(value)
        
        # Create feature array
        features_array = np.array([features])
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Get cultivar name
        cultivar_name = cultivar_names[prediction]
        confidence = probabilities[prediction] * 100
        
        # Prepare all probabilities
        all_probabilities = {
            name: f"{prob*100:.1f}%" 
            for name, prob in zip(cultivar_names, probabilities)
        }
        
        return render_template('index.html',
                             prediction_text=f"Predicted Cultivar: {cultivar_name}",
                             cultivar_class=f"Class {prediction}",
                             confidence=f"{confidence:.1f}%",
                             probabilities=all_probabilities,
                             feature_names=feature_names,
                             cultivar_names=cultivar_names)
    
    except Exception as e:
        return render_template('index.html',
                             prediction_text=f'Error: {str(e)}',
                             feature_names=feature_names,
                             cultivar_names=cultivar_names)

if __name__ == '__main__':
    app.run(debug=True)