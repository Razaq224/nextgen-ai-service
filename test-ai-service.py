#!/usr/bin/env python3
"""
Quick test script for AI Symptom Checker Service
Run this to test if the service is working correctly
"""

import requests
import json
import sys

# Check if rapidfuzz is installed
try:
    import rapidfuzz
    print("✅ rapidfuzz is installed")
except ImportError:
    print("❌ rapidfuzz is not installed. Run: pip install rapidfuzz==3.5.2")
    sys.exit(1)

BASE_URL = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_symptom_check(symptoms):
    """Test symptom check endpoint"""
    print(f"\nTesting symptom check with: '{symptoms}'")
    try:
        response = requests.post(
            f"{BASE_URL}/api/symptom-check",
            json={"symptoms": symptoms},
            timeout=30
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Extracted Symptoms: {result.get('extractedSymptoms', [])}")
            print(f"Possible Conditions: {result.get('possibleConditions', [])}")
            print(f"Confidence: {result.get('confidence', 0):.2%}")
            print(f"Specialization: {result.get('suggestedSpecialization', 'N/A')}")
            print(f"Recommendation: {result.get('recommendation', 'N/A')[:200]}...")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("AI Symptom Checker Service Test")
    print("=" * 50)
    
    # Test health
    if not test_health():
        print("\n❌ Health check failed. Is the service running?")
        print("Start it with: python app.py")
        exit(1)
    
    # Test with correct spelling
    print("\n" + "=" * 50)
    test_symptom_check("I have been feeling fever, headache, nausea, cold and cough from past 2 days")
    
    # Test with typos
    print("\n" + "=" * 50)
    test_symptom_check("I have been feeling fiver, headake, nausia, cold and coff from past 2 days")
    
    # Test with more typos
    print("\n" + "=" * 50)
    test_symptom_check("I have fivir and fevar with couhg and head ache")
    
    print("\n" + "=" * 50)
    print("Tests completed!")

