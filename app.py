from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ml_service.symptom_checker import SymptomCheckerService
import uvicorn
import logging
import traceback

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="NextGen Healthcare AI Service", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ML service
try:
    logger.info("Initializing ML service...")
    ml_service = SymptomCheckerService()
    logger.info("ML service initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize ML service: {str(e)}")
    logger.error(traceback.format_exc())
    ml_service = None

class SymptomRequest(BaseModel):
    symptoms: str  # Natural language input like "I have been feeling cough, cold, fatigue in limbs"

class SymptomResponse(BaseModel):
    possibleConditions: list[str]
    recommendation: str
    suggestedSpecialization: str
    confidence: float
    extractedSymptoms: list[str]

@app.get("/")
def root():
    return {"status": "AI Symptom Checker Service is running"}

@app.get("/health")
def health():
    if ml_service is None:
        return {"status": "unhealthy", "model_loaded": False, "error": "ML service not initialized"}
    return {"status": "healthy", "model_loaded": ml_service.is_model_ready()}

@app.post("/api/symptom-check", response_model=SymptomResponse)
async def check_symptoms(request: SymptomRequest):
    try:
        if ml_service is None:
            logger.error("ML service is not initialized")
            raise HTTPException(status_code=503, detail="AI service is not ready. Please check server logs.")
        
        if not request.symptoms or len(request.symptoms.strip()) == 0:
            raise HTTPException(status_code=400, detail="Symptoms text cannot be empty")
        
        logger.info(f"Processing symptoms: {request.symptoms[:100]}...")
        
        # Process symptoms using NLP
        result = ml_service.predict_from_text(request.symptoms)
        
        logger.info(f"Successfully processed. Extracted {len(result.get('extracted_symptoms', []))} symptoms")
        
        return SymptomResponse(
            possibleConditions=result["conditions"],
            recommendation=result["recommendation"],
            suggestedSpecialization=result["specialization"],
            confidence=result["confidence"],
            extractedSymptoms=result["extracted_symptoms"]
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing symptoms: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error processing symptoms: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)


