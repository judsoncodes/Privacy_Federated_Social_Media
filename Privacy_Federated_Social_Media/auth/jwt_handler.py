"""
JWT Authentication handler for federated learning clients
"""
import jwt
import datetime
import secrets

# In production, use environment variables or secure key management
SECRET_KEY = "federated_learning_secret_key_change_in_production"
ALGORITHM = "HS256"

# Simple client registry (in production, use database)
REGISTERED_CLIENTS = {
    "client_1": {"id": "client_1", "name": "Client 1", "active": True},
    "client_2": {"id": "client_2", "name": "Client 2", "active": True},
    "client_3": {"id": "client_3", "name": "Client 3", "active": True},
    "client_4": {"id": "client_4", "name": "Client 4", "active": True},
    "client_5": {"id": "client_5", "name": "Client 5", "active": True},
    "api_user": {"id": "api_user", "name": "API User", "active": True},
}

def generate_token(client_id, expires_hours=24):
    """Generate JWT token for a client"""
    if client_id not in REGISTERED_CLIENTS:
        return None
    
    if not REGISTERED_CLIENTS[client_id]["active"]:
        return None
    
    payload = {
        "client_id": client_id,
        "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=expires_hours),
        "iat": datetime.datetime.utcnow(),
        "type": "client_auth"
    }
    
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token):
    """Verify JWT token and return client info"""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        client_id = payload.get("client_id")
        
        if client_id not in REGISTERED_CLIENTS:
            return None
        
        if not REGISTERED_CLIENTS[client_id]["active"]:
            return None
        
        return {
            "client_id": client_id,
            "client_info": REGISTERED_CLIENTS[client_id]
        }
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

def generate_api_key():
    """Generate a simple API key for basic authentication"""
    return secrets.token_urlsafe(32)

# Pre-generated API keys for development
DEV_API_KEYS = {
    "dev_key_client_1": "client_1",
    "dev_key_client_2": "client_2", 
    "dev_key_client_3": "client_3",
    "dev_key_client_4": "client_4",
    "dev_key_client_5": "client_5",
    "dev_key_api_user": "api_user",
}

def verify_api_key(api_key):
    """Verify API key and return client_id"""
    client_id = DEV_API_KEYS.get(api_key)
    if client_id and REGISTERED_CLIENTS.get(client_id, {}).get("active"):
        return client_id
    return None

if __name__ == "__main__":
    # Generate tokens for all clients
    print("=== JWT Tokens for Development ===")
    for client_id in REGISTERED_CLIENTS:
        token = generate_token(client_id)
        print(f"{client_id}: {token}")
    
    print("\n=== API Keys for Development ===")
    for api_key, client_id in DEV_API_KEYS.items():
        print(f"{client_id}: {api_key}")