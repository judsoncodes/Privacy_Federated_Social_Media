#!/usr/bin/env python3
"""
Simple Frontend Integration Test

Tests the basic functionality of the upgraded frontend with the DP-SGD API.
"""

import requests
import json
import os

# Test configuration
API_BASE_URL = "https://localhost:8000"
TEST_API_KEY = "dev_key_api_user"

def test_api_connection():
    """Test basic API connectivity"""
    print("🔗 Testing API Connection")
    print("-" * 30)
    
    try:
        # Disable SSL warnings for self-signed certificates
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        session = requests.Session()
        session.verify = False
        
        # Test health endpoint
        response = session.get(f"{API_BASE_URL}/health", timeout=5)
        
        if response.status_code == 200:
            health = response.json()
            print(f"✅ API is healthy")
            print(f"   Model loaded: {health.get('model_loaded')}")
            print(f"   Tokenizer loaded: {health.get('tokenizer_loaded')}")
            
            model_info = health.get('model_info', {})
            if model_info:
                print(f"   DP-SGD trained: {model_info.get('privacy_trained')}")
            
            return True
        else:
            print(f"❌ API health check failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ API connection failed: {e}")
        print("   Make sure to start the API server: python api.py")
        return False

def test_authentication():
    """Test API authentication"""
    print("\n🔑 Testing Authentication")
    print("-" * 30)
    
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        session = requests.Session()
        session.verify = False
        
        # Test auth endpoint
        response = session.get(
            f"{API_BASE_URL}/auth/info",
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            timeout=5
        )
        
        if response.status_code == 200:
            auth_info = response.json()
            print(f"✅ Authentication successful")
            print(f"   Client: {auth_info.get('client_id')}")
            print(f"   Name: {auth_info.get('client_info', {}).get('name')}")
            return True
        else:
            print(f"❌ Authentication failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Authentication test failed: {e}")
        return False

def test_sentiment_prediction():
    """Test sentiment prediction"""
    print("\n🎯 Testing Sentiment Prediction")
    print("-" * 30)
    
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        session = requests.Session()
        session.verify = False
        
        # Test prediction
        test_text = "This product is absolutely amazing! I love it!"
        response = session.post(
            f"{API_BASE_URL}/predict",
            json={"text": test_text},
            headers={
                "Authorization": f"Bearer {TEST_API_KEY}",
                "Content-Type": "application/json"
            },
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction successful")
            print(f"   Text: '{test_text[:30]}...'")
            print(f"   Sentiment: {result.get('sentiment')}")
            print(f"   Confidence: {result.get('confidence', 0):.3f}")
            print(f"   Probability: {result.get('probability', 0):.3f}")
            
            # Check for model info
            model_info = result.get('model_info')
            if model_info:
                print(f"   ✅ DP-SGD model info present")
                print(f"      Training: {model_info.get('training_method', 'Unknown')}")
            else:
                print(f"   ⚠️  DP-SGD model info missing")
            
            return True
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            try:
                error = response.json()
                print(f"   Error: {error.get('detail', 'Unknown error')}")
            except:
                pass
            return False
            
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False

def test_frontend_file():
    """Test frontend file exists and has expected content"""
    print("\n🌐 Testing Frontend File")
    print("-" * 30)
    
    frontend_path = "frontend/index.html"
    
    if not os.path.exists(frontend_path):
        print(f"❌ Frontend file not found: {frontend_path}")
        return False
    
    try:
        with open(frontend_path, 'r') as f:
            content = f.read()
        
        # Check for key elements
        checks = [
            ("DP-SGD", "DP-SGD title"),
            ("apiKey", "API key input"),
            ("postContent", "Text input area"),
            ("analyzeSentiment", "Analyze function"),
            ("sentimentEmoji", "Emoji display"),
            ("progressFill", "Progress bar"),
            ("model_info", "Model info handling")
        ]
        
        passed = 0
        for check, description in checks:
            if check in content:
                print(f"   ✅ {description}")
                passed += 1
            else:
                print(f"   ❌ {description} missing")
        
        print(f"✅ Frontend file validation: {passed}/{len(checks)} checks passed")
        return passed == len(checks)
        
    except Exception as e:
        print(f"❌ Frontend file test failed: {e}")
        return False

def main():
    """Run basic frontend integration tests"""
    print("🧪 FRONTEND INTEGRATION TEST")
    print("=" * 50)
    print("Testing basic functionality of the upgraded system")
    print()
    
    tests = [
        ("API Connection", test_api_connection),
        ("Authentication", test_authentication),
        ("Sentiment Prediction", test_sentiment_prediction),
        ("Frontend File", test_frontend_file),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST RESULTS")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Basic frontend integration tests passed!")
        print("\n✅ SYSTEM READY:")
        print("   • API server is functional")
        print("   • Authentication is working")
        print("   • Sentiment analysis is operational")
        print("   • Frontend file is properly configured")
        
        print(f"\n🚀 NEXT STEPS:")
        print("1. Open frontend/index.html in your browser")
        print("2. Use API key: dev_key_api_user")
        print("3. Enter text and test sentiment analysis")
        print("4. Verify DP-SGD privacy information is displayed")
    else:
        print("⚠️  Some tests failed. Check the issues above.")
        
        if not results[0][1]:  # API connection failed
            print("\n💡 TO START THE API SERVER:")
            print("   python api.py")
        
        print("\n💡 TO VIEW THE FRONTEND:")
        print("   open frontend/index.html")

if __name__ == "__main__":
    main()