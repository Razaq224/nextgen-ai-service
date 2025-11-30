# 🤖 AI Symptom Checker Service

A Natural Language Processing (NLP) based symptom checker that analyzes patient symptoms in natural language and predicts possible medical conditions.

## 🎯 Features

- **Natural Language Processing**: Accepts symptoms in natural language (e.g., "I have been feeling cough, cold, fatigue in limbs")
- **ML Model from Scratch**: Trained on custom dataset, not using pre-trained APIs
- **Symptom Extraction**: Automatically extracts symptoms from text using NLP
- **Disease Prediction**: Predicts top 3 possible conditions with confidence scores
- **Specialization Recommendation**: Suggests appropriate medical specialization
- **Precautions & Recommendations**: Provides medical advice and precautions

## 📋 Prerequisites

- Python 3.8+
- pip (Python package manager)

## 🚀 Setup

### Step 1: Install Python Dependencies

```powershell
cd C:\backend\ai-service
pip install -r requirements.txt
```

### Step 2: Train the Model

The model will automatically train on first run. Training data is loaded from:
- `../AI Model/dataset.csv`
- `../AI Model/Symptom-severity.csv`
- `../AI Model/symptom_Description.csv`
- `../AI Model/symptom_precaution.csv`

### Step 3: Start the Service

```powershell
python app.py
```

The service will run on: `http://localhost:5000`

## 🔌 API Endpoints

### Health Check
```
GET /health
```

### Check Symptoms
```
POST /api/symptom-check
Content-Type: application/json

{
  "symptoms": "I have been feeling cough, cold, fatigue in limbs"
}
```

### Response
```json
{
  "possibleConditions": ["Common Cold", "Flu", "Pneumonia"],
  "recommendation": "Rest, drink fluids, and monitor symptoms...",
  "suggestedSpecialization": "Pulmonology",
  "confidence": 0.85,
  "extractedSymptoms": ["cough", "cold", "fatigue"]
}
```

## 🧠 How It Works

1. **NLP Preprocessing**: 
   - Tokenizes input text
   - Removes stopwords
   - Lemmatizes words
   - Extracts symptom keywords

2. **Symptom Extraction**:
   - Matches extracted keywords with symptom database
   - Uses pattern matching for common symptom variations
   - Maps natural language to medical symptoms

3. **Disease Prediction**:
   - Uses TF-IDF vectorization
   - Multinomial Naive Bayes classifier
   - Returns top 3 predictions with confidence scores

4. **Specialization Mapping**:
   - Analyzes symptoms and predicted disease
   - Maps to appropriate medical specialization
   - Provides recommendations

## 📊 Model Architecture

- **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Classifier**: Multinomial Naive Bayes
- **Features**: 5000 max features, bigrams (1-2 word combinations)
- **Training Data**: ~4920 disease-symptom combinations

## 🔗 Integration with Spring Boot

The Spring Boot backend will call this service at:
```
POST http://localhost:5000/api/symptom-check
```

## 🧪 Testing

### Test with curl:
```bash
curl -X POST http://localhost:5000/api/symptom-check \
  -H "Content-Type: application/json" \
  -d '{"symptoms": "I have been feeling cough, cold, fatigue in limbs"}'
```

### Test with PowerShell:
```powershell
$body = @{
    symptoms = "I have been feeling cough, cold, fatigue in limbs"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:5000/api/symptom-check" -Method POST -Body $body -ContentType "application/json"
```

## 📝 Notes

- Model trains automatically on first run (takes ~1-2 minutes)
- Trained model is saved in `ml_service/models/` directory
- Model will reload from saved files on subsequent runs (faster startup)
- NLP processing handles common symptom variations and synonyms

## 🐛 Troubleshooting

### "Module not found" errors
```powershell
pip install -r requirements.txt
```

### "NLTK data not found"
The script will automatically download NLTK data on first run.

### "Dataset not found"
Make sure the `AI Model` folder is in the parent directory (`../AI Model/`)

### Port 5000 already in use
Change port in `app.py`:
```python
uvicorn.run(app, host="0.0.0.0", port=5001)  # Change to 5001
```



