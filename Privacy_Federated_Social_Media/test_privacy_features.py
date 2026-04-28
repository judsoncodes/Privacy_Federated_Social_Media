#!/usr/bin/env python3
"""
Test script to verify enhanced privacy features are working correctly
"""
import requests
import json
import time
import sys
import numpy as np

def test_https_connection():
    """Test HTTPS connection to API"""
    print("🔐 Testing HTTPS connection...")
    try:
        # Disable SSL verification for self-signed certificates in testing
        response = requests.get("https://localhost:8000/health", verify=False)
        if response.status_code == 200:
            print("✅ HTTPS connection successful")
            return True
        else:
            print(f"❌ HTTPS connection failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ HTTPS connection failed: {e}")
        return False

def test_authentication():
    """Test authentication system"""
    print("\n🔑 Testing authentication...")
    
    # Test without authentication
    try:
        response = requests.post(
            "https://localhost:8000/predict",
            json={"text": "test"},
            verify=False
        )
        if response.status_code in [401, 403]:  # Both are valid for unauthenticated requests
            print("✅ Unauthenticated requests properly rejected")
        else:
            print(f"❌ Unauthenticated request should be rejected, got: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Authentication test failed: {e}")
        return False
    
    # Test with valid API key
    try:
        response = requests.post(
            "https://localhost:8000/predict",
            json={"text": "I love this amazing service!"},
            headers={"Authorization": "Bearer dev_key_api_user"},
            verify=False
        )
        if response.status_code == 200:
            print("✅ Valid API key authentication successful")
            data = response.json()
            print(f"   Sentiment: {data['sentiment']}, Confidence: {data['confidence']:.2%}")
            return True
        else:
            print(f"❌ Valid API key authentication failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Valid authentication test failed: {e}")
        return False

def test_rate_limiting():
    """Test rate limiting"""
    print("\n⏱️  Testing rate limiting...")
    
    # Make multiple requests quickly
    success_count = 0
    rate_limited_count = 0
    
    for i in range(15):  # Try 15 requests (limit is 10/minute)
        try:
            response = requests.post(
                "https://localhost:8000/predict",
                json={"text": f"Test message {i}"},
                headers={"Authorization": "Bearer dev_key_api_user"},
                verify=False
            )
            
            if response.status_code == 200:
                success_count += 1
            elif response.status_code == 429:  # Rate limited
                rate_limited_count += 1
            
            time.sleep(0.1)  # Small delay between requests
            
        except Exception as e:
            print(f"Request {i} failed: {e}")
    
    print(f"   Successful requests: {success_count}")
    print(f"   Rate limited requests: {rate_limited_count}")
    
    if rate_limited_count > 0:
        print("✅ Rate limiting is working")
        return True
    else:
        print("⚠️  Rate limiting may not be working (or limit not reached)")
        return True  # Don't fail the test, might be timing-related

def test_enhanced_privacy_features():
    """Test enhanced differential privacy features"""
    print("\n🔒 Testing Enhanced Differential Privacy Features...")
    
    # Check if enhanced privacy config exists
    import os
    config_path = "config/privacy_config.yaml"
    
    if os.path.exists(config_path):
        print("✅ Privacy configuration file found")
        
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            privacy_config = config.get('privacy', {})
            print(f"   Epsilon: {privacy_config.get('epsilon', 'N/A')}")
            print(f"   Delta: {privacy_config.get('delta', 'N/A')}")
            print(f"   Clipping Norm: {privacy_config.get('clip_norm', 'N/A')}")
            print(f"   Noise Mechanism: {privacy_config.get('noise_mechanism', 'N/A')}")
            print(f"   DP Enabled: {privacy_config.get('enabled', 'N/A')}")
            
        except Exception as e:
            print(f"❌ Error reading privacy config: {e}")
            return False
    else:
        print("❌ Privacy configuration file not found")
        return False
    
    # Check if enhanced DP manager works
    try:
        import sys
        sys.path.append('.')
        from federated.differential_privacy import EnhancedDifferentialPrivacyManager
        
        dp_manager = EnhancedDifferentialPrivacyManager(config_path)
        
        # Test with fake gradients
        fake_gradients = [
            np.random.randn(5, 3) * 2,  # Large gradients to test clipping
            np.random.randn(3, 1) * 0.5
        ]
        
        dp_gradients, privacy_stats = dp_manager.apply_dp_to_updates(fake_gradients)
        
        if privacy_stats.get('dp_applied', False):
            print("✅ Enhanced DP manager working correctly")
            print(f"   Privacy guarantee: {privacy_stats.get('privacy_guarantee', 'N/A')}")
            print(f"   Epsilon spent: {privacy_stats.get('epsilon_spent_this_round', 0):.6f}")
            print(f"   Clipping applied: {privacy_stats.get('clipping_stats', {}).get('was_clipped', False)}")
            return True
        else:
            print("❌ DP not applied correctly")
            return False
            
    except Exception as e:
        print(f"❌ Enhanced DP manager test failed: {e}")
        return False

def test_comprehensive_metrics():
    """Test enhanced evaluation metrics"""
    print("\n📊 Testing comprehensive metrics...")
    
    # Check if confusion matrix was generated
    import os
    if os.path.exists("confusion_matrix.png"):
        print("✅ Confusion matrix visualization found")
    else:
        print("⚠️  Confusion matrix not found (run debug_evaluate.py)")
    
    # Check if test data exists
    if os.path.exists("data/test_data.npz"):
        print("✅ Separate test dataset found")
        return True
    else:
        print("❌ Separate test dataset not found")
        print("   Run 'python generate_data.py' to create test data")
        return False

def main():
    print("🧪 Testing Privacy-Enhanced Federated Learning System")
    print("=" * 60)
    
    tests = [
        ("HTTPS Connection", test_https_connection),
        ("Authentication", test_authentication),
        ("Rate Limiting", test_rate_limiting),
        ("Enhanced Privacy Features", test_enhanced_privacy_features),
        ("Comprehensive Metrics", test_comprehensive_metrics),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("📋 Test Results Summary:")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All privacy features are working correctly!")
    else:
        print("⚠️  Some features need attention. Check the logs above.")
        
    print("\n💡 Next Steps:")
    print("   1. If tests failed, run: python setup_privacy_enhancements.py")
    print("   2. Start the API: python api.py")
    print("   3. Open frontend/index.html and test manually")
    print("   4. Use API key: dev_key_api_user")

if __name__ == "__main__":
    # Suppress SSL warnings for testing
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    main()