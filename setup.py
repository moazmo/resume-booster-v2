#!/usr/bin/env python3
"""
Resume Booster V2.0 - Quick Setup Script
Automated setup for production deployment
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    """Main setup function"""
    print("🚀 Resume Booster V2.0 - Quick Setup")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 11):
        print("❌ Python 3.11+ required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detected")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("⚠️  Continuing with existing packages...")
    
    # Run initial pipeline (optional)
    response = input("\n❓ Run ML pipeline to ensure models are ready? (y/N): ")
    if response.lower() == 'y':
        if not run_command("python ml_pipeline.py run", "Running ML pipeline"):
            print("⚠️  Pipeline failed, but web app should still work with existing models")
    
    print("\n🎉 Setup completed!")
    print("\n🚀 To start the application:")
    print("   cd webapp/backend")
    print("   python professional_api.py")
    print("\n🌐 Then visit: http://localhost:8000")

if __name__ == "__main__":
    main()
