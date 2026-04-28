# Privacy-Centric Social Media Sentiment Analysis (Federated Learning)

This project demonstrates a **privacy-preserving sentiment analysis system** using **Federated Learning** with **Differential Privacy**. It allows multiple clients to collaboratively train a global sentiment model without ever sharing their raw private data with a central server.

## 🔒 Privacy Features (NEW!)

- **Differential Privacy**: Mathematical privacy guarantees using Gaussian noise
- **HTTPS Encryption**: All API communication is encrypted
- **Client Authentication**: JWT tokens and API keys prevent unauthorized access
- **Rate Limiting**: Protection against DoS attacks (10 requests/minute)
- **Privacy Budget Tracking**: Monitor privacy expenditure per client
- **No Data Logging**: Server never stores or logs user input

## Features

- **Federated Averaging (FedAvg)**: Aggregates model updates from clients
- **Privacy Preservation**: Raw text data remains on client devices; only weight updates are shared
- **LSTM Model**: Lightweight text classification model
- **FastAPI Backend**: Serves predictions using the aggregated global model
- **Web Frontend**: Enhanced interface with authentication and privacy indicators
- **Comprehensive Metrics**: Precision, recall, F1-score, confusion matrix

## Project Structure

- `run_federated.py`: Main script to simulate privacy-enhanced federated training
- `api.py`: Enhanced backend API with HTTPS, authentication, and rate limiting
- `federated/`: Core FL logic with differential privacy (Client/Server)
- `models/`: LSTM model definition
- `data/`: Synthetic client data + separate test set
- `auth/`: JWT authentication system
- `config/ssl/`: HTTPS certificates
- `frontend/`: Enhanced web interface with authentication

## 🚀 Quick Setup

### Automated Setup (Recommended)
```bash
python setup_privacy_enhancements.py
```

This will:
- Install all dependencies
- Generate SSL certificates
- Create authentication tokens
- Generate enhanced dataset
- Train the privacy-enhanced model
- Run comprehensive evaluation

### Manual Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate SSL Certificates**
   ```bash
   python config/ssl/generate_cert.py
   ```

3. **Generate Data** (Enhanced with test split)
   ```bash
   python generate_data.py
   ```

## How to Run

### 1. Train the Privacy-Enhanced Federated Model
Run the training script with differential privacy enabled:
```bash
python run_federated.py
```
*Features differential privacy, privacy budget tracking, and comprehensive logging.*

### 2. Start the Enhanced Backend API
Start the FastAPI server with HTTPS and authentication:
```bash
python api.py
```
The API will run at `https://localhost:8000` (HTTPS) with authentication required.

### 3. Open the Enhanced Frontend
Open `frontend/index.html` in your web browser.

**Authentication Required:**
- Use API key: `dev_key_api_user`
- Or any client key: `dev_key_client_1`, `dev_key_client_2`, etc.

**Features:**
- Secure authentication
- Enhanced privacy notices
- Confidence scores
- Better error handling

## 🔑 Development API Keys

For testing purposes, use these pre-generated API keys:

- **API User**: `dev_key_api_user`
- **Client 1**: `dev_key_client_1`
- **Client 2**: `dev_key_client_2`
- **Client 3**: `dev_key_client_3`
- **Client 4**: `dev_key_client_4`
- **Client 5**: `dev_key_client_5`

## 📊 Enhanced Evaluation

Run comprehensive evaluation with proper test set:
```bash
python debug_evaluate.py
```

**New Metrics:**
- Precision, Recall, F1-Score
- Confusion Matrix (saved as PNG)
- Classification Report
- Confidence Analysis
- Proper train/test separation

## 🔒 Privacy Guarantees

### Differential Privacy
- **Epsilon (ε)**: 1.0 per client (configurable)
- **Delta (δ)**: 1e-5
- **Mechanism**: Gaussian noise addition to weight updates
- **Budget Tracking**: Automatic privacy expenditure monitoring

### Data Protection
- Raw text never leaves client devices
- Only noisy weight updates are transmitted
- Server cannot reconstruct individual training samples
- HTTPS encryption protects data in transit
- No logging of user inputs

### Authentication & Access Control
- JWT token-based authentication
- API key fallback for development
- Rate limiting prevents abuse
- Client identification for audit trails

## 🆕 What's New in This Version

### Privacy Enhancements
- ✅ Differential privacy with configurable ε and δ
- ✅ Privacy budget tracking per client
- ✅ HTTPS encryption for all communications
- ✅ JWT/API key authentication system
- ✅ Rate limiting (10 requests/minute per IP)

### Model & Evaluation Improvements
- ✅ Separate test dataset (never seen during training)
- ✅ Comprehensive metrics (precision, recall, F1)
- ✅ Confusion matrix visualization
- ✅ Confidence score calculation
- ✅ Enhanced error handling and validation

### Frontend Enhancements
- ✅ Authentication interface
- ✅ Enhanced privacy notices
- ✅ Better error messages and status indicators
- ✅ Responsive design improvements
- ✅ Keyboard shortcuts (Ctrl+Enter to analyze)

### Developer Experience
- ✅ Automated setup script
- ✅ Enhanced logging and debugging
- ✅ Privacy audit reports
- ✅ Development API keys
- ✅ Comprehensive documentation

## 🔧 Configuration

### Privacy Settings
Edit `federated/differential_privacy.py`:
```python
DifferentialPrivacyManager(
    epsilon=1.0,    # Privacy budget per client
    delta=1e-5,     # Privacy breach probability
    sensitivity=1.0 # L2 sensitivity
)
```

### Authentication
Edit `auth/jwt_handler.py` to:
- Add/remove clients
- Change secret keys
- Modify token expiration

### Rate Limiting
Edit `api.py` to adjust rate limits:
```python
@limiter.limit("10/minute")  # Modify this line
```

## 📈 Privacy Budget Monitoring

The system automatically tracks privacy expenditure:

```bash
=== PRIVACY REPORT (Round 10) ===
Total clients: 5
Client 1: 0.500000 epsilon spent [OK]
Client 2: 0.500000 epsilon spent [OK]
Client 3: 0.500000 epsilon spent [OK]
Client 4: 0.500000 epsilon spent [OK]
Client 5: 0.500000 epsilon spent [OK]
Average privacy spent: 0.500000
```

## 🚨 Security Notes

### For Development
- Uses self-signed SSL certificates (browser will show warnings)
- Pre-generated API keys for testing
- Simplified privacy accounting

### For Production
- Use proper SSL certificates (Let's Encrypt)
- Generate secure random API keys
- Implement proper privacy accounting (use tensorflow-privacy)
- Add database for client management
- Implement proper logging and monitoring

## Privacy Note

The enhanced backend API loads the **global model** but does **not** log or store any user input. It performs inference in memory and returns the result. All client updates are protected by differential privacy, ensuring that individual training samples cannot be reconstructed from the global model.

**Mathematical Privacy Guarantee**: With differential privacy parameters ε=1.0 and δ=1e-5, the system provides formal privacy guarantees that limit information leakage about individual training samples.

## 🤝 Contributing

This enhanced version demonstrates production-ready privacy features for federated learning. Key areas for further development:

1. **Advanced Privacy**: Secure aggregation, homomorphic encryption
2. **Scalability**: Asynchronous training, client selection
3. **Real Data**: Integration with real sentiment datasets
4. **Mobile Clients**: TensorFlow Lite deployment
5. **Monitoring**: Prometheus metrics, Grafana dashboards

## 📄 License

This project is for educational and research purposes, demonstrating privacy-preserving machine learning techniques.
