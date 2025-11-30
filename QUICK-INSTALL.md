# ⚡ Quick Install Guide - Windows

## Problem
`python-Levenshtein` requires Visual Studio Build Tools on Windows, which is a pain to install.

## ✅ Solution
I've replaced it with **`rapidfuzz`** which has pre-built wheels - no compilation needed!

## 🚀 Install (3 Steps)

### Step 1: Upgrade pip
```powershell
python -m pip install --upgrade pip
```

### Step 2: Install dependencies
```powershell
cd C:\backend\ai-service
pip install -r requirements.txt
```

### Step 3: Verify installation
```powershell
python -c "import rapidfuzz; print('✅ rapidfuzz installed!')"
```

## ✅ That's It!

Now you can start the service:
```powershell
python app.py
```

## 🐛 If You Still Have Issues

### Issue: pandas/numpy build errors

**Try installing with pre-built wheels:**
```powershell
pip install --only-binary :all: numpy pandas scikit-learn
pip install -r requirements.txt
```

### Issue: "pip is not recognized"

**Use python -m pip:**
```powershell
python -m pip install -r requirements.txt
```

### Issue: Permission errors

**Run PowerShell as Administrator**, or use:
```powershell
pip install --user -r requirements.txt
```

## 📦 What's in requirements.txt

- ✅ `rapidfuzz==3.5.2` - Fuzzy matching (replaces fuzzywuzzy+Levenshtein)
- ✅ All other dependencies have pre-built wheels for Windows
- ✅ No compilation needed!

## 🎉 Benefits

- ✅ **No Visual Studio needed** - All packages have pre-built wheels
- ✅ **Faster installation** - No compilation time
- ✅ **Same functionality** - Typo correction works perfectly
- ✅ **Better performance** - rapidfuzz is faster than fuzzywuzzy

---

**You're all set! Start the service and test it! 🚀**


