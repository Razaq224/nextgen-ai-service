# 🔤 Typo Handling in AI Symptom Checker

## Overview

The AI Symptom Checker now handles common typos and spelling mistakes using **fuzzy string matching** and **pre-defined typo mappings**.

## How It Works

### 1. Common Typo Mappings

The system recognizes common typos for symptoms:

| Typo | Correct | Example |
|------|---------|---------|
| `fiver`, `fivir`, `fevar`, `feber` | `fever` | "I have fiver" → fever |
| `coff`, `cogh` | `cough` | "I have coff" → cough |
| `headake` | `headache` | "I have headake" → headache |
| `nausia`, `nausa` | `nausea` | "I feel nausia" → nausea |
| `fatige` | `fatigue` | "I have fatige" → fatigue |

### 2. Fuzzy String Matching

For typos not in the pre-defined list, the system uses **fuzzy string matching**:

- Uses `fuzzywuzzy` library (Levenshtein distance)
- Matches words with 75%+ similarity
- Automatically corrects to the closest symptom

### 3. Multi-Word Symptom Matching

The system also handles typos in multi-word symptoms:
- "stomach pain" → matches even with typos
- "chest pain" → fuzzy matched
- "joint pain" → automatically corrected

## Examples

### Example 1: Common Typos
**Input:** `I have been feeling fiver, headake, nausia, cold and coff from past 2 days`

**Output:**
- Extracted Symptoms: `fever`, `headache`, `nausea`, `continuous_sneezing`, `cough`
- All typos automatically corrected!

### Example 2: Fuzzy Matching
**Input:** `I have fivir and fevar with couhg`

**Output:**
- `fivir` → `fever` (fuzzy matched)
- `fevar` → `fever` (fuzzy matched)
- `couhg` → `cough` (fuzzy matched)

### Example 3: Mixed Correct and Incorrect
**Input:** `I have fever and headake with nausia`

**Output:**
- `fever` → matched (correct spelling)
- `headake` → `headache` (typo corrected)
- `nausia` → `nausea` (typo corrected)

## Configuration

### Adjusting Fuzzy Match Threshold

In `ml_service/symptom_checker.py`:

```python
# Single word matching (default: 75%)
matched_symptom_key = self._fuzzy_match_symptom(token, threshold=75)

# Multi-word matching (default: 80%)
matched_symptom_key = self._fuzzy_match_symptom(two_word, threshold=80)
```

**Lower threshold** = More lenient (matches more typos, but might have false positives)
**Higher threshold** = More strict (fewer false positives, but might miss some typos)

### Adding More Typo Mappings

Edit `common_symptom_keywords` in `_extract_symptoms()`:

```python
common_symptom_keywords = {
    'fever': 'fever', 
    'fiver': 'fever',      # Add your typo here
    'fivir': 'fever',      # Add your typo here
    # ... more mappings
}
```

## Testing

### Test with Python Script

```python
python test-ai-service.py
```

### Test with API

```powershell
$body = @{
    symptoms = "I have fiver and headake"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:5000/api/symptom-check" -Method POST -Body $body -ContentType "application/json"
```

## Limitations

1. **Very severe typos** might not be matched (e.g., "fevr" vs "fever" - 4 characters)
2. **Context-dependent** - Some words might match incorrectly if they're similar to symptoms
3. **Language-specific** - Only handles English typos

## Future Improvements

- [ ] Add more common typo patterns
- [ ] Use machine learning for typo correction
- [ ] Add context-aware typo correction
- [ ] Support for multiple languages
- [ ] Learn from user corrections

## Troubleshooting

### Issue: Typos not being corrected

**Solution:**
1. Check if the typo is in `common_symptom_keywords`
2. Lower the fuzzy match threshold
3. Check logs for extracted symptoms

### Issue: Too many false positives

**Solution:**
1. Increase the fuzzy match threshold
2. Add more specific symptom mappings
3. Review and refine common typo patterns

---

**✅ Your AI Symptom Checker now handles typos like a pro!**


