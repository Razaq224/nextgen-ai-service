# 🪟 Windows Installation Guide - AI Service Dependencies

## Problem

On Windows, some Python packages (like `python-Levenshtein`) require C compilation, which needs Visual Studio Build Tools. This can be problematic.

## ✅ Solution: Use RapidFuzz Instead

I've replaced `fuzzywuzzy` + `python-Levenshtein` with **`rapidfuzz`**, which:
- ✅ Has pre-built wheels for Windows (no compilation needed)
- ✅ Is faster than fuzzywuzzy
- ✅ Works out of the box on Windows
- ✅ Same functionality for typo correction

## 🚀 Quick Install

### Option 1: Use the Install Script (Recommended)

```powershell
cd C:\backend\ai-service
.\install-dependencies.ps1
```

### Option 2: Manual Install

```powershell
cd C:\backend\ai-service

# Upgrade pip first
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Install Without Cache (If Option 2 Fails)

```powershell
pip install --no-cache-dir -r requirements.txt
```

## 📦 What Changed

### Before (Required Visual Studio):
```
fuzzywuzzy==0.18.0
python-Levenshtein==0.21.1  # ❌ Requires Visual Studio on Windows
```

### After (No Compilation Needed):
```
rapidfuzz==3.5.2  # ✅ Pre-built wheels, works on Windows
```

## ✅ Verification

After installation, verify it works:

```powershell
python -c "import rapidfuzz; print('rapidfuzz installed successfully!')"
```

Expected output:
```
rapidfuzz installed successfully!
```

## 🧪 Test the Installation

```powershell
# Start the AI service
python app.py
```

You should see:
```
Initializing SymptomCheckerService...
Loading and preparing training data...
Training on 4920 samples...
Model trained successfully!
INFO:     Uvicorn running on http://0.0.0.0:5000
```

## 🐛 Troubleshooting

### Issue: "pip is not recognized"

**Solution:**
```powershell
# Make sure Python is in PATH, or use:
python -m pip install -r requirements.txt
```

### Issue: "Failed to build wheel for pandas"

**Solution 1:** Upgrade pip and try again:
```powershell
python -m pip install --upgrade pip
pip install --upgrade setuptools wheel
pip install -r requirements.txt
```

**Solution 2:** Install pandas separately first:
```powershell
pip install pandas==2.0.3
pip install -r requirements.txt
```

### Issue: "ERROR: Failed building wheel for numpy"

**Solution:** Use pre-built wheels:
```powershell
pip install --only-binary :all: numpy==1.26.4
pip install -r requirements.txt
```

### Issue: "ModuleNotFoundError: No module named 'rapidfuzz'"

**Solution:**
```powershell
pip install rapidfuzz==3.5.2
```

### Issue: Still Having Problems?

**Try installing in a virtual environment:**

```powershell
# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Run the service
python app.py
```

## 📋 Dependencies List

The updated `requirements.txt` includes:

- `fastapi==0.104.1` - Web framework
- `uvicorn==0.24.0` - ASGI server
- `pydantic==2.5.0` - Data validation
- `numpy==1.26.4` - Numerical computing
- `pandas==2.0.3` - Data analysis
- `scikit-learn==1.3.2` - Machine learning
- `nltk==3.8.1` - Natural language processing
- `python-multipart==0.0.6` - File uploads
- `python-dotenv==1.0.0` - Environment variables
- `rapidfuzz==3.5.2` - **Fuzzy string matching (replaces fuzzywuzzy+Levenshtein)**

## ✅ All Set!

Once installation is complete, you can:

1. **Start the AI service:**
   ```powershell
   python app.py
   ```

2. **Test it:**
   ```powershell
   python test-ai-service.py
   ```

3. **Use it in your application:**
   - Start Spring Boot backend
   - Start React frontend
   - Test through the UI

## 🎉 Benefits of RapidFuzz

- ✅ **No compilation needed** - Pre-built wheels for Windows
- ✅ **Faster** - Optimized C++ implementation
- ✅ **Same API** - Drop-in replacement for fuzzywuzzy
- ✅ **Better maintained** - Active development
- ✅ **Works everywhere** - Windows, Linux, macOS

---

**Your AI Symptom Checker is ready to use with typo correction! 🚀**


