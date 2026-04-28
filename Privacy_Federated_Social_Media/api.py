from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import json
import numpy as np
import os
import sys
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# Add auth directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'auth'))
from jwt_handler import verify_token, verify_api_key

app = FastAPI(title="Private Federated Sentiment API", version="1.0.0")

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# Security
security = HTTPBearer()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "saved_model/dp_sgd_federated_model.keras"  # Using DP-SGD model
TOKENIZER_PATH = "tokenizer.json"
MAX_LEN = 50  # Updated to match training configuration

model = None
tokenizer = None

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    probability: float
    client_id: str
    model_info: dict
    
    class Config:
        protected_namespaces = ()

class AuthenticatedUser(BaseModel):
    client_id: str
    client_info: dict

def get_current_user(credentials: HTTPAuthorizationCredentials = Security(security)) -> AuthenticatedUser:
    """Authenticate user using JWT token or API key"""
    token = credentials.credentials
    
    # Try JWT first
    user_info = verify_token(token)
    if user_info:
        return AuthenticatedUser(
            client_id=user_info["client_id"],
            client_info=user_info["client_info"]
        )
    
    # Try API key
    client_id = verify_api_key(token)
    if client_id:
        from jwt_handler import REGISTERED_CLIENTS
        return AuthenticatedUser(
            client_id=client_id,
            client_info=REGISTERED_CLIENTS[client_id]
        )
    
    raise HTTPException(
        status_code=401,
        detail="Invalid authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

@app.on_event("startup")
def load_resources():
    global model, tokenizer
    try:
        print(f"🔒 Loading DP-SGD trained federated model from {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✅ DP-SGD federated model loaded successfully")
        print(f"   Model architecture: {len(model.layers)} layers")
        print(f"   Model was trained with differential privacy (DP-SGD)")
        print(f"   Inference will NOT apply DP (privacy preserved during training)")
        
        print(f"📝 Loading tokenizer from {TOKENIZER_PATH}...")
        with open(TOKENIZER_PATH, 'r') as f:
            tokenizer_data = json.load(f)
            tokenizer = tokenizer_from_json(json.dumps(tokenizer_data))
        print(f"✅ Tokenizer loaded successfully")
        print(f"   Vocabulary size: {tokenizer.num_words}")
        print(f"   Max sequence length: {MAX_LEN}")
        
        print("🚀 API ready for DP-SGD federated model inference")
    except Exception as e:
        print(f"❌ Error loading resources: {e}")
        print("   Make sure the DP-SGD federated model has been trained")
        print("   Run: python run_federated.py")

@app.get("/health")
def health_check():
    """Health check endpoint with DP-SGD model information"""
    model_info = {}
    if model is not None:
        model_info = {
            "layers": len(model.layers),
            "trainable_params": model.count_params(),
            "privacy_trained": True,
            "dp_mechanism": "DP-SGD",
            "inference_privacy": "No DP applied during inference"
        }
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "model_info": model_info,
        "privacy_guarantee": "Model trained with DP-SGD, inference is privacy-preserving by design"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_sentiment(
    request: PredictionRequest,
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> PredictionResponse:
    """
    Predict sentiment using DP-SGD trained federated model
    
    PRIVACY GUARANTEE:
    - Model was trained with DP-SGD (differential privacy during training)
    - NO differential privacy applied during inference (not needed)
    - Input text is NOT logged or stored anywhere
    - Only prediction results are returned
    """
    global model, tokenizer
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="DP-SGD federated model not loaded")
    
    # Input validation
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    if len(request.text) > 1000:  # Limit input length
        raise HTTPException(status_code=400, detail="Text too long (max 1000 characters)")
    
    try:
        # Tokenize and preprocess (same as training)
        sequences = tokenizer.texts_to_sequences([request.text])
        padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
        
        # INFERENCE: No DP applied here (privacy was ensured during training)
        # The DP-SGD trained model provides privacy guarantees without inference-time DP
        prediction = model.predict(padded, verbose=0)[0]
        
        # Handle both binary and 3-class classification
        if len(prediction) == 1:
            # Binary classification (legacy support)
            prob = prediction[0]
            sentiment = "positive" if prob > 0.5 else "negative"
            confidence = max(prob, 1 - prob)
            probability = float(prob)
        else:
            # 3-class classification (new)
            class_probs = prediction
            predicted_class = np.argmax(class_probs)
            confidence = float(class_probs[predicted_class])
            
            # Map class indices to sentiment labels
            sentiment_map = {0: "negative", 1: "positive", 2: "neutral"}
            sentiment = sentiment_map[predicted_class]
            probability = float(class_probs[predicted_class])
        
        # Model information for transparency
        model_info = {
            "training_method": "Federated Learning with DP-SGD",
            "privacy_mechanism": "Differential Privacy during training",
            "inference_privacy": "No DP needed - privacy preserved by training",
            "model_type": "DP-SGD Federated Sentiment Classifier"
        }
        
        # IMPORTANT: Input text is NOT logged anywhere for privacy
        return PredictionResponse(
            sentiment=sentiment,
            confidence=float(confidence),
            probability=probability,
            client_id=current_user.client_id,
            model_info=model_info
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/privacy-tradeoff")
def get_privacy_tradeoff(current_user: AuthenticatedUser = Depends(get_current_user)):
    """Get privacy-utility trade-off analysis"""
    try:
        # Load the privacy trade-off analysis
        analysis_path = "privacy_tradeoff_analysis.json"
        if os.path.exists(analysis_path):
            with open(analysis_path, 'r') as f:
                analysis = json.load(f)
        else:
            # Generate analysis if not exists
            from privacy_tradeoff_analyzer import PrivacyTradeoffAnalyzer
            analyzer = PrivacyTradeoffAnalyzer()
            analysis = analyzer.save_analysis(analysis_path)
        
        return {
            "success": True,
            "privacy_budget": analysis.get("privacy_budget", {}),
            "model_comparison": analysis.get("model_comparison", {}),
            "utility_impact": analysis.get("utility_impact", {}),
            "trade_off_summary": analysis.get("trade_off_summary", {}),
            "client_id": current_user.client_id
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Privacy trade-off analysis error: {str(e)}")

@app.get("/auth/info")
def get_auth_info(current_user: AuthenticatedUser = Depends(get_current_user)):
    """Get current user authentication info"""
    return {
        "client_id": current_user.client_id,
        "client_info": current_user.client_info,
        "authenticated": True
    }

if __name__ == "__main__":
    import uvicorn
    
    # For development, use HTTP to avoid certificate issues
    print("Starting server with HTTP for development...")
    uvicorn.run(app, host="0.0.0.0", port=8002)
