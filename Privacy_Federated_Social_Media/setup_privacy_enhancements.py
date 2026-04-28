#!/usr/bin/env python3
"""
Setup script for privacy enhancements to the federated learning project
"""
import os
import subprocess
import sys

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    print("🚀 Setting up Privacy-Enhanced Federated Learning System")
    print("=" * 60)
    
    # 1. Install dependencies
    print("\n📦 Installing required dependencies...")
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("⚠️  Some packages may have failed to install. Please check manually.")
    
    # 2. Generate SSL certificates
    print("\n🔐 Generating SSL certificates for HTTPS...")
    if not run_command("python config/ssl/generate_cert.py", "Generating SSL certificates"):
        print("⚠️  SSL certificate generation failed. HTTPS may not work.")
    
    # 3. Generate authentication tokens
    print("\n🔑 Generating authentication tokens...")
    if not run_command("python auth/jwt_handler.py", "Generating JWT tokens"):
        print("⚠️  Token generation failed. Check auth/jwt_handler.py")
    
    # 4. Generate enhanced data with test split
    print("\n📊 Generating enhanced dataset with proper train/test split...")
    if not run_command("python generate_data.py", "Generating enhanced dataset"):
        print("⚠️  Data generation failed. Check generate_data.py")
    
    # 5. Run federated training with privacy
    print("\n🤖 Running privacy-enhanced federated training...")
    if not run_command("python run_federated.py", "Running federated training"):
        print("⚠️  Federated training failed. Check run_federated.py")
    
    # 6. Test the enhanced evaluation
    print("\n📈 Testing enhanced evaluation with comprehensive metrics...")
    if not run_command("python debug_evaluate.py", "Running enhanced evaluation"):
        print("⚠️  Evaluation failed. Check debug_evaluate.py")
    
    print("\n" + "=" * 60)
    print("🎉 Setup Complete!")
    print("\n✨ Privacy Enhancements Added:")
    print("   • Differential Privacy with Gaussian noise")
    print("   • HTTPS encryption for API communication")
    print("   • JWT/API key authentication")
    print("   • Rate limiting (10 requests/minute)")
    print("   • Comprehensive evaluation metrics")
    print("   • Separate test dataset")
    print("   • Privacy budget tracking")
    print("   • Enhanced frontend with authentication")
    
    print("\n🚀 Next Steps:")
    print("   1. Start the API server:")
    print("      python api.py")
    print("   2. Open frontend/index.html in your browser")
    print("   3. Use API key: dev_key_api_user")
    print("   4. Test sentiment analysis with privacy protection!")
    
    print("\n📋 Development API Keys:")
    print("   • client_1: dev_key_client_1")
    print("   • client_2: dev_key_client_2") 
    print("   • api_user: dev_key_api_user")
    
    print("\n🔒 Privacy Features:")
    print("   • All client updates include differential privacy noise")
    print("   • Privacy budgets are tracked per client")
    print("   • No raw data is ever shared with the server")
    print("   • HTTPS encryption protects data in transit")
    print("   • Authentication prevents unauthorized access")

if __name__ == "__main__":
    main()