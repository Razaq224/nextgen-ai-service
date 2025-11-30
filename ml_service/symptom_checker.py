import os
import time
import pandas as pd
import numpy as np
import pickle
import re
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from rapidfuzz import fuzz, process

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_FILE = os.path.join(MODEL_DIR, 'symptom_checker_model.pkl')
VECTORIZER_FILE = os.path.join(MODEL_DIR, 'vectorizer.pkl')
LABEL_ENCODER_FILE = os.path.join(MODEL_DIR, 'label_encoder.pkl')
DATASET_SNAPSHOT_FILE = os.path.join(MODEL_DIR, 'training_dataset.pkl')

MAX_ENHANCED_ROWS = int(os.getenv('AI_MAX_ENHANCED_ROWS', '200000'))
MAX_ROWS_PER_DISEASE = int(os.getenv('AI_MAX_ROWS_PER_DISEASE', '500'))
MIN_ROWS_PER_DISEASE_TARGET = int(os.getenv('AI_MIN_ROWS_PER_DISEASE', '120'))
PRIORITY_DISEASES_FOR_BALANCING = {
    name.strip().lower()
    for name in os.getenv(
        'AI_PRIORITY_DISEASES',
        'Chikungunya,Bronchial Asthma,Asthma,Heart attack,Diabetes,Paralysis (brain hemorrhage)'
    ).split(',')
    if name.strip()
}

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

class SymptomCheckerService:
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.vectorizer = None
        self.symptom_mapping = {}
        self.disease_descriptions = {}
        self.disease_precautions = {}
        self.specialization_mapping = {}
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self._disease_symptom_cache = None
        # Temporary flag to track if we're in data loading phase (to avoid circular dependency)
        self._loading_data = True
        
        print("Initializing SymptomCheckerService...")
        try:
            # Always load symptom mapping and disease descriptions (needed for symptom extraction and recommendations)
            self._load_symptom_mappings()
            self._loading_data = False
            
            # Try to load saved model first (much faster!)
            if self._load_model():
                print("Loaded saved model from disk. Skipping training.")
                self._build_disease_symptom_cache()
                print("SymptomCheckerService initialized successfully!")
            else:
                # No saved model found, need to train from scratch
                print("No saved model found. Training new model from datasets...")
                self._loading_data = True
                self._load_data()
                self._loading_data = False
                self._train_model()
                self._build_disease_symptom_cache()
                print("SymptomCheckerService initialized successfully!")
        except Exception as e:
            print(f"Error initializing SymptomCheckerService: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def _load_symptom_mappings(self):
        """Load symptom mappings and disease descriptions (needed even if model is pre-trained)"""
        base_path = os.path.join(os.path.dirname(__file__), '..', '..', 'AI Model')
        
        # Load symptom severity (needed for symptom extraction)
        severity_path = os.path.join(base_path, 'Symptom-severity.csv')
        severity_df = pd.read_csv(severity_path)
        self.symptom_mapping = dict(zip(severity_df['Symptom'].str.lower(), severity_df['Symptom']))
        
        # Load disease descriptions
        desc_path = os.path.join(base_path, 'symptom_Description.csv')
        desc_df = pd.read_csv(desc_path)
        self.disease_descriptions = dict(zip(desc_df['Disease'].str.lower(), desc_df['Description']))
        
        # Load precautions
        prec_path = os.path.join(base_path, 'symptom_precaution.csv')
        if os.path.exists(prec_path):
            prec_df = pd.read_csv(prec_path)
            self.disease_precautions = {}
            for idx, row in prec_df.iterrows():
                disease = str(row['Disease']).lower()
                precautions = []
                for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
                    if col in prec_df.columns and pd.notna(row[col]):
                        precautions.append(str(row[col]))
                if precautions:
                    self.disease_precautions[disease] = precautions
        
        # Create specialization mapping
        self._create_specialization_mapping()
    
    def _load_data(self):
        """Load datasets and create symptom mapping (only needed for training)"""
        base_path = os.path.join(os.path.dirname(__file__), '..', '..', 'AI Model')
        
        # Load base dataset
        dataset_path = os.path.join(base_path, 'dataset.csv')
        self.df = pd.read_csv(dataset_path)
        self._reset_augmentation_counters()
        
        # Augment with enhanced datasets
        self._augment_from_enhanced(base_path)
        self._rebalance_underrepresented_diseases()
        self._save_training_dataset()
        self._build_disease_symptom_cache()

    def _reset_augmentation_counters(self):
        self._augmented_rows_loaded = 0

    def _remaining_aug_capacity(self):
        if MAX_ENHANCED_ROWS <= 0:
            return None
        used = getattr(self, '_augmented_rows_loaded', 0)
        return max(0, MAX_ENHANCED_ROWS - used)

    def _limit_augmented_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        limited = df
        if MAX_ROWS_PER_DISEASE > 0 and 'Disease' in limited.columns:
            limited = limited.groupby('Disease', group_keys=False).head(MAX_ROWS_PER_DISEASE)
        remaining = self._remaining_aug_capacity()
        if remaining is None:
            return limited
        if remaining <= 0:
            return limited.iloc[0:0]
        if len(limited) > remaining:
            limited = limited.sample(n=remaining, random_state=42)
        return limited

    def _add_augmented_rows(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        self.df = pd.concat([self.df, df], ignore_index=True)
        self._augmented_rows_loaded = getattr(self, '_augmented_rows_loaded', 0) + len(df)
        return len(df)
    
    def _rebalance_underrepresented_diseases(self):
        """Upsample priority / rare diseases so they are not drowned out by large datasets."""
        if MIN_ROWS_PER_DISEASE_TARGET <= 0 or 'Disease' not in self.df.columns:
            return
        disease_counts = self.df['Disease'].value_counts()
        additions = []
        for disease, count in disease_counts.items():
            disease_lower = disease.lower()
            if count <= 0:
                continue
            needs_balance = (
                disease_lower in PRIORITY_DISEASES_FOR_BALANCING or
                count < MIN_ROWS_PER_DISEASE_TARGET / 2
            )
            if not needs_balance or count >= MIN_ROWS_PER_DISEASE_TARGET:
                continue
            needed = MIN_ROWS_PER_DISEASE_TARGET - count
            source_rows = self.df[self.df['Disease'] == disease]
            if source_rows.empty:
                continue
            sampled = source_rows.sample(
                n=needed,
                replace=True,
                random_state=min(99991, needed * 7)
            )
            additions.append(sampled)
        if additions:
            self.df = pd.concat([self.df] + additions, ignore_index=True)

    def _save_training_dataset(self):
        if not hasattr(self, 'df') or not isinstance(self.df, pd.DataFrame):
            return
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            self.df.to_pickle(DATASET_SNAPSHOT_FILE)
        except Exception as exc:
            print(f"Warning: Failed to save training dataset snapshot: {exc}")

    def _load_training_dataset(self) -> bool:
        if os.path.exists(DATASET_SNAPSHOT_FILE):
            try:
                self.df = pd.read_pickle(DATASET_SNAPSHOT_FILE)
                self._build_disease_symptom_cache()
                return True
            except Exception as exc:
                print(f"Warning: Failed to load training dataset snapshot: {exc}")
        return False
    
    def _build_disease_symptom_cache(self):
        """Pre-compute per-disease symptom sets for fast overlap scoring."""
        if not hasattr(self, 'df') or self.df is None:
            self._disease_symptom_cache = {}
            return
        symptom_cols = [col for col in self.df.columns if col.startswith('Symptom')]
        cache = {}
        for _, row in self.df.iterrows():
            disease = str(row.get('Disease', '')).strip()
            if not disease:
                continue
            sym_set = cache.setdefault(disease, set())
            for col in symptom_cols:
                val = row.get(col)
                if pd.isna(val):
                    continue
                sval = str(val).strip()
                if not sval or sval.lower() == 'nan':
                    continue
                sym_set.add(sval.lower().replace('_', ' ').strip())
        self._disease_symptom_cache = cache
    
    def _augment_from_enhanced(self, base_path: str) -> None:
        """Augment self.df with any additional datasets placed under AI Model/enhanced_datasets"""
        try:
            # Support multiple naming variants
            candidate_dirs = []
            for name in os.listdir(base_path):
                full = os.path.join(base_path, name)
                if os.path.isdir(full) and 'enhance' in name.lower():
                    candidate_dirs.append(full)
            if not candidate_dirs:
                enhanced_dir = os.path.join(base_path, 'enhanced_datasets')
                if os.path.isdir(enhanced_dir):
                    candidate_dirs = [enhanced_dir]
            if not candidate_dirs:
                return
            
            added_rows = 0
            for root_dir in candidate_dirs:
                for root, _, files in os.walk(root_dir):
                    for fname in files:
                        fpath = os.path.join(root, fname)
                        lower = fname.lower()
                        try:
                            if lower.endswith('.csv'):
                                added_rows += self._augment_from_csv(fpath)
                            elif lower.endswith('.jsonl'):
                                added_rows += self._augment_from_jsonl(fpath)
                            elif lower.endswith('.json'):
                                added_rows += self._augment_from_json(fpath)
                        except Exception as e:
                            print(f"[enhanced_datasets] Failed to load '{fpath}': {e}")
            if added_rows > 0:
                print(f"[enhanced_datasets] Added {added_rows} rows from enhanced datasets")
        except Exception as e:
            print(f"[enhanced_datasets] Error during augmentation: {e}")

    def _normalize_records(self, disease: str, symptoms_list: List[str]) -> List[dict]:
        """Convert disease + list of symptoms into our wide-row records (cap 17)"""
        if not disease or not symptoms_list:
            return []
        cleaned = []
        for s in symptoms_list:
            if s is None:
                continue
            sval = str(s).strip()
            if not sval or sval.lower() == 'nan':
                continue
            cleaned.append(sval)
        if not cleaned:
            return []
        rec = {'Disease': disease}
        for idx, sym in enumerate(cleaned[:17], start=1):
            rec[f'Symptom_{idx}'] = sym
        return [rec]

    def _augment_from_csv(self, fpath: str) -> int:
        """Load CSV files with various formats"""
        try:
            df_extra = pd.read_csv(fpath, low_memory=False)
        except Exception as e:
            print(f"[enhanced_datasets] Error reading CSV '{fpath}': {e}")
            return 0

        df_extra_columns = [str(c).strip() for c in df_extra.columns]
        added = 0

        # If we did not detect any disease-like column, it's likely the CSV has no header.
        # Re-read with header=None and assign default column names.
        if not any('disease' in c.lower() for c in df_extra_columns):
            try:
                df_extra = pd.read_csv(fpath, header=None, low_memory=False)
                col_count = len(df_extra.columns)
                if col_count > 0:
                    new_columns = ['Disease'] + [f'Symptom_{i}' for i in range(1, col_count)]
                    df_extra.columns = new_columns
                    df_extra_columns = new_columns
                else:
                    df_extra_columns = []
            except Exception as e:
                print(f"[enhanced_datasets] Error re-reading headerless CSV '{fpath}': {e}")
                return 0
        
        # Case 1: Wide format (Disease, Symptom_1, Symptom_2, ...)
        if 'Disease' in df_extra_columns and any(col.startswith('Symptom') for col in df_extra_columns):
            symptom_cols = [c for c in df_extra_columns if c.startswith('Symptom')]
            normalized = []
            for _, row in df_extra.iterrows():
                disease = str(row.get('Disease', '')).strip()
                if not disease or disease.lower() == 'nan':
                    continue
                symptoms = []
                for c in symptom_cols:
                    val = row.get(c)
                    if pd.isna(val):
                        continue
                    sval = str(val).strip()
                    if sval and sval.lower() != 'nan':
                        symptoms.append(sval)
                if symptoms:
                    normalized += self._normalize_records(disease, symptoms)
            if normalized:
                df_new = pd.DataFrame(normalized)
                df_new = self._limit_augmented_rows(df_new)
                return self._add_augmented_rows(df_new)
            return 0
        
        # Case 2: Long format (disease, symptom columns)
        lower_cols = {c.lower(): c for c in df_extra_columns}
        disease_col = (lower_cols.get('disease') or lower_cols.get('diagnosis') or 
                      lower_cols.get('condition') or lower_cols.get('label') or
                      lower_cols.get('icd10code') or lower_cols.get('condition_name'))
        symptom_col = (lower_cols.get('symptom') or lower_cols.get('symptoms') or
                      lower_cols.get('evidence') or lower_cols.get('evidences'))
        
        if disease_col and symptom_col:
            normalized = []
            for _, row in df_extra.iterrows():
                disease = str(row.get(disease_col, '')).strip()
                if not disease or disease.lower() == 'nan':
                    continue
                raw_symptoms = row.get(symptom_col)
                if isinstance(raw_symptoms, list):
                    symptoms_list = [str(s).strip() for s in raw_symptoms if s and str(s).strip()]
                else:
                    sval = '' if pd.isna(raw_symptoms) else str(raw_symptoms)
                    # Split by common delimiters
                    parts = [p.strip() for p in re.split(r'[;,|\n]', sval) if p.strip() and p.strip().lower() != 'nan']
                    symptoms_list = parts
                if symptoms_list:
                    normalized += self._normalize_records(disease, symptoms_list)
            if normalized:
                df_new = pd.DataFrame(normalized)
                df_new = self._limit_augmented_rows(df_new)
                return self._add_augmented_rows(df_new)
            return 0
        
        # Case 3: DDXPlus format - check for condition/evidence structure
        if 'condition' in lower_cols or 'icd10code' in lower_cols:
            # Try to find evidence columns
            evidence_cols = [c for c in df_extra_columns if 'evidence' in c.lower() or 'symptom' in c.lower()]
            if evidence_cols:
                normalized = []
                for _, row in df_extra.iterrows():
                    disease = str(row.get(lower_cols.get('condition') or lower_cols.get('icd10code') or '', '')).strip()
                    if not disease or disease.lower() == 'nan':
                        continue
                    symptoms = []
                    for col in evidence_cols:
                        val = row.get(col)
                        if pd.notna(val):
                            sval = str(val).strip()
                            if sval and sval.lower() != 'nan':
                                symptoms.append(sval)
                    if symptoms:
                        normalized += self._normalize_records(disease, symptoms)
            if normalized:
                df_new = pd.DataFrame(normalized)
                df_new = self._limit_augmented_rows(df_new)
                return self._add_augmented_rows(df_new)
            return 0
        
        # Case 4: datasets with "diseases" column and binary indicator columns (0/1)
        diseases_col = lower_cols.get('diseases')
        if diseases_col:
            symptom_cols = [col for col in df_extra_columns if col != diseases_col]
            normalized = []
            for _, row in df_extra.iterrows():
                disease = str(row.get(diseases_col, '')).strip()
                if not disease:
                    continue
                symptoms = []
                for col in symptom_cols:
                    val = row.get(col)
                    if pd.isna(val):
                        continue
                    is_positive = False
                    try:
                        if float(val) > 0:
                            is_positive = True
                    except Exception:
                        val_str = str(val).strip().lower()
                        if val_str in {'1', 'true', 'yes', 'y'}:
                            is_positive = True
                    if not is_positive:
                        continue
                    symptom_name = str(col).strip().lower()
                    symptom_name = re.sub(r'[^a-z0-9]+', '_', symptom_name).strip('_')
                    if symptom_name:
                        symptoms.append(symptom_name)
                if symptoms:
                    normalized += self._normalize_records(disease, symptoms)
            if normalized:
                df_new = pd.DataFrame(normalized)
                df_new = self._limit_augmented_rows(df_new)
                return self._add_augmented_rows(df_new)
            return 0

        print(f"[enhanced_datasets] Skipping '{fpath}': unsupported CSV schema (columns: {df_extra_columns[:5]})")
        return added

    def _augment_from_json(self, fpath: str) -> int:
        """Load JSON files - handles DDXPlus format and standard JSON"""
        import json
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle DDXPlus format: conditions or evidences
            fname_lower = os.path.basename(fpath).lower()
            if 'condition' in fname_lower and isinstance(data, list):
                # DDXPlus conditions file - store condition IDs for later matching
                # We'll match these with evidences from CSV files
                return 0  # Skip for now, will be handled by CSV files
            
            # Handle standard JSON formats
            records = data if isinstance(data, list) else data.get('data', [])
            if records:
                return self._normalize_and_add_records(records, fpath)
            
            # Try other common structures
            if isinstance(data, dict):
                # Try common keys
                for key in ['items', 'records', 'results', 'diseases', 'symptoms']:
                    if key in data and isinstance(data[key], list):
                        return self._normalize_and_add_records(data[key], fpath)
            
            return 0
        except Exception as e:
            print(f"[enhanced_datasets] Error reading JSON '{fpath}': {e}")
            return 0

    def _augment_from_jsonl(self, fpath: str) -> int:
        """Load JSONL files - handles natural language symptom descriptions"""
        import json
        records = []
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        records.append(obj)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"[enhanced_datasets] Error reading JSONL '{fpath}': {e}")
            return 0
        
        return self._normalize_and_add_records_from_nl(records, fpath)

    def _normalize_and_add_records_from_nl(self, records: List[dict], fpath: str) -> int:
        """Extract symptoms from natural language and create training records"""
        if not records:
            return 0
        
        normalized = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            
            # Look for disease/diagnosis in output_text, target, label, etc.
            disease = None
            for key in ['output_text', 'target', 'diagnosis', 'disease', 'condition', 'label', 'icd10code']:
                if key in rec and rec[key]:
                    disease = str(rec[key]).strip()
                    if disease:
                        break
            
            if not disease:
                continue
            
            # Look for symptom text in input_text, text, symptoms, etc.
            symptom_text = None
            for key in ['input_text', 'text', 'symptoms', 'symptom_text', 'description']:
                if key in rec and rec[key]:
                    symptom_text = str(rec[key]).strip()
                    if symptom_text:
                        break
            
            if not symptom_text:
                continue
            
            # Extract symptoms from natural language using our extraction function
            # But use a simplified version that doesn't require full initialization
            extracted_symptoms = self._extract_symptoms_simple(symptom_text)
            
            if extracted_symptoms:
                normalized += self._normalize_records(disease, extracted_symptoms)
        
        if normalized:
            df_new = pd.DataFrame(normalized)
            df_new = self._limit_augmented_rows(df_new)
            added = self._add_augmented_rows(df_new)
            if added == 0 and normalized:
                print(f"[enhanced_datasets] Reached augmentation limit while processing '{fpath}'.")
            return added
        
        print(f"[enhanced_datasets] Skipping '{fpath}': no mappable records ({len(records)} records processed)")
        return 0

    def _extract_symptoms_simple(self, text: str) -> List[str]:
        """Simplified symptom extraction for data loading phase - uses same mappings as main extraction"""
        text_lower = text.lower()
        extracted = []
        matched_symptoms = set()
        
        # Use the same comprehensive mappings as the main extraction function
        symptom_mappings = {
            'dehydration': ['thirst', 'thirsty', 'polydipsia', 'excessive thirst', 'increased thirst', 
                           'extreme thirst', 'always thirsty', 'feeling thirsty', 'dehydration', 
                           'dry mouth', 'mouth dry', 'dry throat'],
            'polyuria': ['frequent urination', 'urinate frequently', 'urinating a lot', 'pee a lot', 
                        'going to bathroom a lot', 'excessive urination', 'increased urination', 'polyuria'],
            'excessive_hunger': ['excessive hunger', 'increased hunger', 'extreme hunger', 'always hungry', 
                                'very hungry', 'constant hunger'],
            'increased_appetite': ['increased appetite', 'appetite increased', 'eating more'],
            'weight_loss': ['weight loss', 'losing weight', 'lost weight'],
            'blurred_and_distorted_vision': ['blurred vision', 'blurry vision', 'vision blur', 
                                            'blurred and distorted vision', 'can\'t see well', 'poor vision'],
            'fatigue': ['fatigue', 'tired', 'tiredness', 'exhausted', 'feeling tired'],
            'bruising': ['slow healing', 'wounds not healing', 'cuts not healing', 'healing slowly', 
                        'wound healing', 'slow wound healing', 'cuts and bruises'],
            'weakness_in_limbs': ['numbness', 'numb', 'feeling numb', 'weakness in limbs', 'weak limbs',
                                 'nerve pain', 'neuropathy', 'weakness'],
            'drying_and_tingling_lips': ['tingling', 'tingle', 'tingling sensation', 'pins and needles'],
            'malaise': ['frequent infections', 'infections', 'getting infections', 'feeling unwell'],
            'sweating': ['sweating', 'sweat', 'cold sweat', 'profuse sweating'],
            'shivering': ['trembling', 'tremor', 'shaking', 'shaky', 'shivering'],
            'anxiety': ['anxiety', 'anxious', 'nervousness'],
            'irritability': ['irritability', 'irritable', 'irritated'],
            'palpitations': ['palpitations', 'rapid heartbeat', 'fast heart rate', 'pounding heartbeat'],
            'altered_sensorium': ['confusion', 'confused', 'mental confusion'],
            'slurred_speech': ['slurred speech', 'slurring'],
            'dizziness': ['dizziness', 'dizzy', 'lightheaded'],
            'high_fever': ['fever', 'feverish', 'high temperature', 'high fever'],
            'cough': ['cough', 'coughing'],
            'headache': ['headache', 'head ache', 'head pain'],
            'nausea': ['nausea', 'nauseous', 'feeling sick'],
            'vomiting': ['vomiting', 'vomit', 'throwing up'],
            'chest_pain': ['chest pain', 'chest discomfort', 'chest pressure'],
            'breathlessness': ['shortness of breath', 'breathlessness', 'difficulty breathing'],
            'chills': ['chills', 'chilly', 'shivering'],
            'muscle_pain': ['muscle aches', 'muscle pain', 'body aches'],
            'back_pain': ['back pain', 'back ache'],
        }
        
        # Match symptoms
        for symptom_key, synonyms in symptom_mappings.items():
            for synonym in synonyms:
                pattern = r'\b' + re.escape(synonym.lower()) + r'\b'
                if re.search(pattern, text_lower):
                    symptom_db_name = self._map_to_db_symptom(symptom_key)
                    if symptom_db_name and symptom_db_name not in matched_symptoms:
                        extracted.append(symptom_db_name)
                        matched_symptoms.add(symptom_db_name)
        
        # Direct matching with symptom database
        for symptom_key, symptom_value in self.symptom_mapping.items():
            symptom_phrase = symptom_key.replace('_', ' ')
            if symptom_phrase in text_lower and symptom_value not in matched_symptoms:
                extracted.append(symptom_value)
                matched_symptoms.add(symptom_value)
        
        return extracted

    def _map_to_db_symptom(self, symptom_key: str) -> str:
        """Map our internal symptom keys to database symptom names"""
        # Try exact match first
        if symptom_key in self.symptom_mapping:
            return self.symptom_mapping[symptom_key]
        
        # Try fuzzy match
        symptom_names = list(self.symptom_mapping.keys())
        symptom_names_normalized = [s.replace('_', ' ') for s in symptom_names]
        best_match = process.extractOne(symptom_key.replace('_', ' '), symptom_names_normalized, 
                                       scorer=fuzz.ratio, score_cutoff=70)
        if best_match:
            matched_name = best_match[0]
            for key in symptom_names:
                if key.replace('_', ' ') == matched_name:
                    return self.symptom_mapping[key]
        
        # If not found, return None (will be skipped)
        return None

    def _normalize_and_add_records(self, records: List[dict], fpath: str) -> int:
        """Heuristically map JSON/JSONL records into (Disease, Symptom_1..n) rows"""
        if not records:
            return 0
        normalized = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            # Heuristic disease keys
            disease = None
            for key in ['disease', 'diagnosis', 'condition', 'label', 'target', 'icd', 'name', 'output_text']:
                if key in rec and rec[key]:
                    disease = str(rec[key]).strip()
                    if disease:
                        break
            # Heuristic symptoms keys
            symptoms_list = []
            for key in ['symptom', 'symptoms', 'features', 'tokens', 'observations', 'evidence', 'evidences']:
                if key in rec and rec[key]:
                    val = rec[key]
                    if isinstance(val, list):
                        symptoms_list = [str(s).strip() for s in val if s]
                    else:
                        sval = str(val)
                        parts = [p.strip() for p in re.split(r'[;,|]', sval) if p.strip()]
                        symptoms_list = parts
                    break
            # Some datasets store nested dicts
            if not symptoms_list:
                for key in ['symptoms', 'features', 'evidences']:
                    if key in rec and isinstance(rec[key], list):
                        names = []
                        for item in rec[key]:
                            if isinstance(item, dict):
                                for nkey in ['name', 'symptom', 'text', 'evidence']:
                                    if nkey in item and item[nkey]:
                                        names.append(str(item[nkey]).strip())
                                        break
                            elif isinstance(item, str):
                                names.append(item)
                        if names:
                            symptoms_list = names
                            break
            if disease and symptoms_list:
                normalized += self._normalize_records(disease, symptoms_list)
        if normalized:
            df_new = pd.DataFrame(normalized)
            df_new = self._limit_augmented_rows(df_new)
            return self._add_augmented_rows(df_new)
        return 0
    
    def _create_specialization_mapping(self):
        """Map diseases to medical specializations"""
        specialization_map = {
            'cardiology': ['heart', 'cardiac', 'chest pain', 'palpitations', 'hypertension', 'heart attack'],
            'dermatology': ['skin', 'rash', 'itching', 'eruptions', 'patches'],
            'gastroenterology': ['stomach', 'abdomen', 'nausea', 'vomiting', 'diarrhea', 'constipation', 'gerd'],
            'neurology': ['headache', 'dizziness', 'seizure', 'nervous', 'mental', 'brain', 'stroke', 'tumor'],
            'orthopedics': ['joint', 'bone', 'pain', 'stiffness', 'back pain', 'spondylosis'],
            'pulmonology': ['cough', 'breathing', 'chest', 'asthma', 'pneumonia'],
            'endocrinology': ['thyroid', 'diabetes', 'hormone', 'metabolism', 'hypoglycemia'],
            'ophthalmology': ['eye', 'vision', 'redness', 'watering'],
            'ent': ['ear', 'nose', 'throat', 'sneezing', 'sinus'],
            'general': ['fever', 'fatigue', 'weakness', 'common cold', 'flu', 'malaria', 'typhoid', 'dengue']
        }
        
        self.specialization_mapping = {}
        for spec, keywords in specialization_map.items():
            for keyword in keywords:
                self.specialization_mapping[keyword] = spec
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess natural language text to extract symptoms"""
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words and len(token) > 2]
        return ' '.join(tokens)
    
    def _fuzzy_match_symptom(self, word: str, threshold: int = 70) -> str:
        """Fuzzy match a word to the closest symptom in the database"""
        symptom_names = list(self.symptom_mapping.keys())
        symptom_names_normalized = [s.replace('_', ' ') for s in symptom_names]
        best_match = process.extractOne(word, symptom_names_normalized, scorer=fuzz.ratio, score_cutoff=threshold)
        if best_match:
            matched_name = best_match[0]
            for key in symptom_names:
                if key.replace('_', ' ') == matched_name:
                    return key
        return None
    
    def _extract_symptoms(self, text: str) -> List[str]:
        """Extract symptoms from natural language using NLP with comprehensive synonym mapping"""
        text_lower = text.lower()
        extracted_symptoms = []
        matched_phrases = set()
        
        # Comprehensive symptom mapping with all variations - mapped to ACTUAL database symptoms
        symptom_mappings = {
            # Thirst and urination - map to dehydration and polyuria (which exist in DB)
            'dehydration': ['thirst', 'thirsty', 'polydipsia', 'excessive thirst', 'increased thirst', 
                           'extreme thirst', 'always thirsty', 'feeling thirsty', 'dehydration', 
                           'dry mouth', 'mouth dry', 'dry throat', 'feeling dehydrated'],
            'polyuria': ['frequent urination', 'urinate frequently', 'urinating a lot', 'pee a lot', 
                        'going to bathroom a lot', 'excessive urination', 'increased urination', 'polyuria'],
            'joint_pain': ['joint pain', 'aching joints', 'joint stiffness', 'joint swelling', 'pain in joints',
                           'debilitating joint pain', 'pain in wrists', 'pain in ankles', 'pain in knees',
                           'wrists hurting', 'ankles hurting', 'bent over posture', 'crippling joint pain',
                           'stiff joints', 'locking joints'],
            'knee_pain': ['knee pain', 'knees hurting', 'pain in knee', 'stiff knee'],
            
            # Diabetes and metabolic - use exact database symptom names
            'excessive_hunger': ['excessive hunger', 'increased hunger', 'extreme hunger', 'always hungry', 
                                'very hungry', 'constant hunger'],
            'increased_appetite': ['increased appetite', 'appetite increased', 'eating more', 'more appetite'],
            'weight_loss': ['weight loss', 'losing weight', 'lost weight', 'weight decreasing'],
            'blurred_and_distorted_vision': ['blurred vision', 'blurry vision', 'vision blur', 
                                            'blurred and distorted vision', 'can\'t see well', 'poor vision', 
                                            'vision problems', 'difficulty seeing', 'visual disturbances'],
            'fatigue': ['fatigue', 'tired', 'tiredness', 'exhausted', 'feeling tired', 'very tired'],
            # Slow healing - map to bruising or weakness (closest matches in DB)
            'bruising': ['slow healing', 'wounds not healing', 'cuts not healing', 'healing slowly', 
                        'wound healing', 'slow wound healing', 'cuts and bruises', 'slow healing of cuts', 'bruising'],
            # Numbness and tingling - map to weakness_in_limbs and drying_and_tingling_lips
            'weakness_in_limbs': ['numbness', 'numb', 'feeling numb', 'loss of sensation', 'numb feeling',
                                 'weakness in limbs', 'limb weakness', 'weak limbs', 'weak arms', 'weak legs',
                                 'nerve pain', 'neuropathy', 'weakness', 'feeling weak', 'muscle weakness'],
            'drying_and_tingling_lips': ['tingling', 'tingle', 'tingling sensation', 'pins and needles', 
                                        'tingling feeling', 'tingling in hand', 'tingling in feet'],
            # Infections - not directly in DB, but we can use malaise or other symptoms
            'malaise': ['frequent infections', 'infections', 'getting infections', 'recurring infections', 
                       'feeling unwell', 'malaise'],
            
            # Hypoglycemia symptoms - all exist in DB
            'sweating': ['sweating', 'sweat', 'perspiration', 'cold sweat', 'profuse sweating', 'sweating a lot'],
            'shivering': ['trembling', 'tremor', 'shaking', 'shaky', 'tremors', 'shivering', 'uncontrollable shaking'],
            'anxiety': ['anxiety', 'anxious', 'nervousness', 'nervous', 'feeling anxious'],
            'irritability': ['irritability', 'irritable', 'irritated', 'acute irritability'],
            'palpitations': ['palpitations', 'rapid heartbeat', 'fast heart rate', 'pounding heartbeat', 
                           'heart beating fast', 'rapid or pounding heartbeat'],
            'altered_sensorium': ['confusion', 'confused', 'mental confusion', 'feeling confused', 
                                 'altered sensorium', 'difficulty concentrating', 'trouble concentrating'],
            'slurred_speech': ['slurred speech', 'slurring', 'speech problems', 'difficulty speaking'],
            'dizziness': ['dizziness', 'dizzy', 'lightheaded', 'lightheadedness', 'feeling dizzy'],
            'weakness_of_one_body_side': ['weakness of one body side', 'one sided weakness', 'weakness on one side'],
            'lack_of_concentration': ['difficulty concentrating', 'trouble concentrating', 'concentration problems', 
                                     'lack of concentration'],
            
            # Common symptoms - all exist in DB
            'high_fever': ['fever', 'feverish', 'high temperature', 'elevated temperature', 'high fever'],
            'mild_fever': ['mild fever', 'low grade fever'],
            'cough': ['cough', 'coughing', 'hacking cough'],
            'headache': ['headache', 'head ache', 'head pain', 'persistent headache', 'heavy headache'],
            'nausea': ['nausea', 'nauseous', 'feeling sick', 'feeling nauseous'],
            'vomiting': ['vomiting', 'vomit', 'throwing up'],
            'chest_pain': ['chest pain', 'chest discomfort', 'chest pressure', 'chest ache', 
                          'chest pain or pressure', 'like an elephant is sitting on me',
                          'tightness in chest', 'chest tightness', 'constricting chest pain'],
            'breathlessness': ['shortness of breath', 'breathlessness', 'difficulty breathing', 
                              'trouble breathing', 'catching breath', 'severe shortness of breath',
                              'struggling to breathe', 'can\'t catch my breath'],
            'chills': ['chills', 'chilly', 'shivering', 'uncontrollable shaking'],
            'muscle_pain': ['muscle aches', 'muscle pain', 'aching muscles', 'body aches', 'muscle aches'],
            'wheezing': ['wheezing', 'wheeze', 'whistling sound when breathing', 'whistling sound in chest'],
            'rash': ['rash', 'skin rash', 'rash across my body', 'body rash', 'red rash', 'maculopapular rash'],
            'back_pain': ['back pain', 'back ache', 'pain in back'],
            'restlessness': ['restlessness', 'restless', 'feeling restless'],
            'lethargy': ['lethargy', 'lethargic', 'feeling lethargic'],
            'irregular_sugar_level': ['irregular sugar level', 'blood sugar', 'sugar level problems'],
        }
        
        # First pass: exact phrase matching
        for symptom_db_key, variations in symptom_mappings.items():
            for variation in variations:
                # Use word boundary to avoid partial matches
                pattern = r'\b' + re.escape(variation) + r'\b'
                if re.search(pattern, text_lower):
                    # Map to database symptom
                    db_symptom = self._map_to_db_symptom(symptom_db_key)
                    if db_symptom and db_symptom not in extracted_symptoms:
                        extracted_symptoms.append(db_symptom)
                        matched_phrases.add(variation)
        
        # Second pass: check database symptoms directly
        processed_text = self._preprocess_text(text)
        token_set = set(processed_text.split())
        
        for symptom_key, symptom_value in self.symptom_mapping.items():
            symptom_phrase = symptom_key.replace('_', ' ')
            symptom_words = set(symptom_phrase.split())
            # Check if all significant words of symptom are in text
            if symptom_words and symptom_words.issubset(token_set):
                if symptom_value not in extracted_symptoms:
                    extracted_symptoms.append(symptom_value)
        
        # Third pass: fuzzy matching for remaining unmatched words
        tokens = processed_text.split()
        for token in tokens:
            if len(token) > 4 and token not in matched_phrases:
                matched_symptom_key = self._fuzzy_match_symptom(token, threshold=80)
                if matched_symptom_key:
                    # Avoid spurious 'itching' unless explicit 'itch' present in raw text
                    if matched_symptom_key == 'itching' and 'itch' not in text_lower:
                        continue
                    symptom_value = self.symptom_mapping.get(matched_symptom_key)
                    if symptom_value and symptom_value not in extracted_symptoms:
                        extracted_symptoms.append(symptom_value)
        
        return extracted_symptoms
    
    def _score_diseases_by_overlap(self, extracted_symptoms: List[str]) -> Dict[str, float]:
        """Score diseases by symptom overlap using the loaded dataset"""
        if not extracted_symptoms:
            return {}
        if not self._disease_symptom_cache:
            self._build_disease_symptom_cache()
        extracted_norm = set([s.lower().replace('_', ' ').strip() for s in extracted_symptoms])
        scores = {}
        disease_symptom_map = self._disease_symptom_cache or {}
        
        # Calculate overlap scores with improved weighting
        for disease, disease_syms in disease_symptom_map.items():
            if not disease_syms:
                continue
            inter = len(extracted_norm.intersection(disease_syms))
            if inter == 0:
                continue
            
            # Jaccard similarity
            union = len(extracted_norm.union(disease_syms))
            jacc = inter / max(1, union)
            
            # Precision: how many of extracted symptoms match (higher = more relevant)
            precision = inter / max(1, len(extracted_norm))
            
            # Recall: how many of disease symptoms are present (higher = better match)
            recall = inter / max(1, len(disease_syms))
            
            # F1-like score: balance precision and recall
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0
            
            # Combined score: favor precision (exact matches) but also consider recall
            # Weight precision more heavily since we want diseases that match user's symptoms
            # SAFETY: Ensure precision, recall, f1 are all in 0-1 range
            precision = max(0.0, min(1.0, precision))
            recall = max(0.0, min(1.0, recall))
            f1 = max(0.0, min(1.0, f1))
            
            combined_score = 0.6 * precision + 0.3 * recall + 0.1 * f1
            
            # SAFETY: Ensure combined_score is in valid 0-1 range before applying bonuses
            combined_score = max(0.0, min(1.0, combined_score))
            
            # Small bonus for high absolute overlap (more symptoms matched = slightly higher confidence)
            # But keep bonuses very small and always cap at 1.0
            if inter >= 4:
                combined_score = min(1.0, combined_score * 1.08)  # 8% boost for 4+ matches, cap at 1.0
            elif inter >= 3:
                combined_score = min(1.0, combined_score * 1.04)  # 4% boost for 3 matches, cap at 1.0
            elif inter >= 2:
                combined_score = min(1.0, combined_score * 1.02)  # 2% boost for 2 matches, cap at 1.0
            
            # Heuristic adjustments for known edge cases
            disease_lower = disease.lower()
            score = combined_score
            # Penalize 'drug reaction' if no skin-related symptoms are present
            if 'drug reaction' in disease_lower:
                skin_symptoms = {'skin rash','itching','dischromic patches','red sore around nose','yellow crust ooze','skin peeling','blister','red spots over body'}
                if len(extracted_norm.intersection(skin_symptoms)) == 0:
                    score *= 0.3
            # Boost for stroke/brain hemorrhage patterns
            if 'paralysis (brain hemorrhage)' in disease_lower:
                neuro_hits = {'weakness of one body side','altered sensorium','slurred speech','headache','vomiting','dizziness'}
                if len(extracted_norm.intersection(neuro_hits)) >= 2:
                    score = min(1.0, score * 1.15)
            # Boost for heart attack pattern
            if 'heart attack' in disease_lower:
                cardiac_core = {'chest pain'}
                cardiac_support = {'sweating','nausea','breathlessness','back pain','fast heart rate','palpitations'}
                if len(extracted_norm.intersection(cardiac_core)) >= 1 and len(extracted_norm.intersection(cardiac_support)) >= 1:
                    score = min(1.0, score * 1.2)
            # Boost for diabetes cluster (polyuria, polydipsia, neuropathy)
            if 'diabetes' in disease_lower:
                diabetes_hits = {
                    'polyuria','dehydration','fatigue','blurred and distorted vision',
                    'bruising','weakness in limbs','drying and tingling lips'
                }
                if len(extracted_norm.intersection(diabetes_hits)) >= 3:
                    score = min(1.0, score * 1.18)
            # Boost for asthma presentation
            if 'asthma' in disease_lower:
                asthma_core = {'breathlessness','wheezing','cough','chest tightness','chest pain'}
                if len(extracted_norm.intersection(asthma_core)) >= 2 and 'wheezing' in extracted_norm:
                    score = min(1.0, score * 1.25)
                elif len(extracted_norm.intersection(asthma_core)) >= 2:
                    score = min(1.0, score * 1.12)
            # Boost for chikungunya signals
            if 'chikungunya' in disease_lower:
                chik_core = {'joint pain','muscle pain','knee pain','high fever','fatigue'}
                chik_rash = {'rash','skin rash','dischromic patches'}
                if len(extracted_norm.intersection(chik_core)) >= 3 and len(extracted_norm.intersection(chik_rash)) >= 1:
                    score = min(1.0, score * 1.35)
                elif len(extracted_norm.intersection(chik_core)) >= 3:
                    score = min(1.0, score * 1.20)
            if 'dengue' in disease_lower:
                dengue_core = {'high fever','chills','joint pain','muscle pain','pain behind the eyes','rash'}
                if len(extracted_norm.intersection(dengue_core)) >= 3 and 'pain behind the eyes' in extracted_norm:
                    score = min(1.0, score * 1.1)
                elif 'rash' not in extracted_norm and 'pain behind the eyes' not in extracted_norm:
                    score *= 0.85

            # FINAL SAFETY CHECK: ensure score is ALWAYS in 0-1 range, never exceed 1.0
            final_score = max(0.0, min(1.0, float(score)))
            # DEBUG: Log if score is suspicious (should never happen)
            if final_score > 1.0:
                print(f"ERROR: Overlap score {final_score} for {disease} exceeds 1.0! precision={precision}, recall={recall}, f1={f1}, inter={inter}")
                final_score = 1.0
            scores[disease] = final_score
        
        return scores
    
    def _prepare_training_data(self):
        """Prepare training data from dataset"""
        symptom_columns = [col for col in self.df.columns if col.startswith('Symptom')]
        
        X = []
        y = []
        
        for _, row in self.df.iterrows():
            symptoms = []
            for col in symptom_columns:
                symptom = str(row[col]).strip()
                if symptom and symptom != 'nan' and symptom != '':
                    symptoms.append(symptom.lower().replace('_', ' '))
            
            if symptoms:
                symptom_text = ' '.join(symptoms)
                X.append(symptom_text)
                y.append(row['Disease'])
        
        return X, y
    
    def _train_model(self):
        """Train the ML model"""
        print("Loading and preparing training data...")
        X, y = self._prepare_training_data()
        
        print(f"Training on {len(X)} samples...")
        
        # Create pipeline with TF-IDF and Naive Bayes
        self.vectorizer = TfidfVectorizer(
            max_features=10000,  # Increased for better feature representation
            ngram_range=(1, 3),  # Include trigrams
            min_df=2,
            max_df=0.95
        )
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Train model
        X_vectorized = self.vectorizer.fit_transform(X)
        self.model = MultinomialNB(alpha=0.5)  # Lower alpha for less smoothing
        self.model.fit(X_vectorized, y_encoded)
        
        print("Model trained successfully!")
        
        # Save model
        self._save_model()
    
    def _save_model(self):
        """Save trained model"""
        os.makedirs(MODEL_DIR, exist_ok=True)
        try:
            with open(MODEL_FILE, 'wb') as f:
                pickle.dump(self.model, f)
            with open(VECTORIZER_FILE, 'wb') as f:
                pickle.dump(self.vectorizer, f)
            with open(LABEL_ENCODER_FILE, 'wb') as f:
                pickle.dump(self.label_encoder, f)
        except Exception as exc:
            print(f"Warning: Failed to persist model artifacts: {exc}")
        else:
            print("Model saved successfully!")
    
    def _load_model(self):
        """Load trained model from disk. Returns True if successful, False otherwise."""
        model_dir = MODEL_DIR
        
        try:
            model_path = os.path.join(model_dir, 'symptom_checker_model.pkl')
            vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
            encoder_path = os.path.join(model_dir, 'label_encoder.pkl')
            
            # Check if all required files exist
            if not all(os.path.exists(p) for p in [model_path, vectorizer_path, encoder_path]):
                return False
            
            # Load all three components
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            # Verify all components were loaded successfully
            if self.model is None or self.vectorizer is None or self.label_encoder is None:
                print("Warning: Model files exist but failed to load completely. Retraining...")
                return False

            if not self._load_training_dataset():
                print("Saved model loaded but training dataset snapshot missing. Reloading datasets...")
                self._load_data()

            return True
        except (FileNotFoundError, IOError, pickle.UnpicklingError, Exception) as e:
            print(f"Could not load saved model: {e}. Will train new model.")
            return False
    
    def is_model_ready(self) -> bool:
        """Check if model is loaded and ready"""
        return self.model is not None and self.vectorizer is not None
    
    def predict_from_text(self, text: str) -> Dict:
        """Predict disease from natural language symptom description"""
        start_time = time.perf_counter()
        extracted_symptoms = self._extract_symptoms(text)
        
        if not extracted_symptoms:
            return {
                "conditions": ["Unable to identify specific symptoms"],
                "recommendation": "Please describe your symptoms in more detail. For example: 'I have been feeling cough, cold, and fatigue.'",
                "specialization": "General Medicine",
                "confidence": 0.0,
                "extracted_symptoms": []
            }
        
        # Create symptom text for prediction
        symptom_text = ' '.join([s.lower().replace('_', ' ') for s in extracted_symptoms])
        
        # Vectorize and predict
        X = self.vectorizer.transform([symptom_text])
        model_proba = self.model.predict_proba(X)[0]
        
        # Get model scores
        model_scores = {}
        for i, prob in enumerate(model_proba):
            if prob > 0.001:  # Only consider diseases with >0.1% probability
                disease = self.label_encoder.inverse_transform([i])[0]
                model_scores[disease] = float(prob)
        
        # Get overlap scores - SAFETY: normalize to ensure 0-1 range
        overlap_scores_raw = self._score_diseases_by_overlap(extracted_symptoms)
        overlap_scores = {}
        if overlap_scores_raw:
            # Find max value
            max_val = max(overlap_scores_raw.values()) if overlap_scores_raw.values() else 1.0
            # Normalize all scores to 0-1 range
            for disease, score in overlap_scores_raw.items():
                score_float = float(score)
                # If max_val > 1.0, normalize by dividing by max_val
                # Otherwise, just clamp to 0-1
                if max_val > 1.0 and max_val > 0:
                    normalized = score_float / max_val
                else:
                    normalized = score_float
                # Final clamp to ensure 0-1 range
                normalized = max(0.0, min(1.0, normalized))
                overlap_scores[disease] = normalized
        else:
            overlap_scores = {}
        
        # Calculate confidence based on symptom count
        num_symptoms = len(extracted_symptoms)
        
        # Combine scores with SAFE calculation
        combined = {}
        all_diseases = set(list(model_scores.keys()) + list(overlap_scores.keys()))
        
        for disease in all_diseases:
            # SAFETY: Clamp both scores to 0-1 range
            m_score = max(0.0, min(1.0, float(model_scores.get(disease, 0.0))))
            o_score = max(0.0, min(1.0, float(overlap_scores.get(disease, 0.0))))
            
            # Weighted combination (70% overlap, 30% model)
            base_score = 0.7 * o_score + 0.3 * m_score
            # SAFETY: Ensure base_score is in 0-1 range
            base_score = max(0.0, min(1.0, base_score))
            
            # Apply symptom-count-based scaling
            # More symptoms = higher max confidence, but still reasonable
            if num_symptoms <= 2:
                final_score = base_score * 0.35  # Max ~35% for 1-2 symptoms
            elif num_symptoms <= 4:
                final_score = base_score * 0.55  # Max ~55% for 3-4 symptoms
            elif num_symptoms <= 6:
                final_score = base_score * 0.70  # Max ~70% for 5-6 symptoms
            else:
                final_score = base_score * 0.80  # Max ~80% for 7+ symptoms
            
            # Small boost for very high overlap, but keep capped
            if o_score > 0.75 and num_symptoms >= 5:
                final_score = min(0.85, final_score * 1.08)  # 8% boost, cap at 85%
            elif o_score > 0.60 and num_symptoms >= 3:
                final_score = min(0.75, final_score * 1.05)  # 5% boost, cap at 75%
            
            # FINAL SAFETY: Always clamp to 0-1
            final_score = max(0.0, min(1.0, float(final_score)))
            combined[disease] = final_score
        
        def _confidence_bounds(count: int):
            if count <= 2:
                return 20.0, 65.0
            if count <= 4:
                return 28.0, 78.0
            if count <= 6:
                return 38.0, 90.0
            return 48.0, 94.0

        lower_bound, upper_bound = _confidence_bounds(num_symptoms)
        top_overlap_lookup = {k.lower(): v for k, v in overlap_scores.items()}

        # Get top 3 predictions with smoother percentage conversion
        disease_scores_unique = {}
        for disease, score in combined.items():
            disease_lower = disease.lower().strip()
            if disease_lower not in disease_scores_unique or score > disease_scores_unique[disease_lower][1]:
                disease_scores_unique[disease_lower] = (disease, score)
        
        if disease_scores_unique:
            sorted_items = sorted(disease_scores_unique.values(), key=lambda x: x[1], reverse=True)
            top = [(d, s) for d, s in sorted_items if s > 0.05][:3]
            if top:
                conditions = [d for d, _ in top]
                confidence_scores = []
                for idx, (disease_name, score) in enumerate(top):
                    score = max(0.0, min(1.0, float(score)))
                    overlap_component = max(
                        0.0,
                        min(1.0, float(top_overlap_lookup.get(disease_name.lower(), 0.0)))
                    )
                    next_score = top[idx + 1][1] if idx + 1 < len(top) else 0.0
                    dominance = max(0.0, score - next_score)
                    confidence_strength = 0.65 * score + 0.25 * overlap_component + 0.10 * dominance
                    if num_symptoms >= 5 and overlap_component > 0.65:
                        confidence_strength += 0.08
                    if num_symptoms >= 7 and score > 0.7:
                        confidence_strength += 0.05
                    confidence_strength = min(1.0, confidence_strength)
                    percentage = lower_bound + (upper_bound - lower_bound) * confidence_strength
                    if dominance > 0.25:
                        percentage = min(upper_bound, percentage + 4.0)
                    if overlap_component > 0.8 and num_symptoms >= 5:
                        percentage = min(upper_bound, percentage + 3.0)
                    confidence_scores.append(round(percentage, 1))
            else:
                top_model = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)[:3]
                conditions = [d for d, _ in top_model]
                confidence_scores = []
                for _, score in top_model:
                    score = max(0.0, min(1.0, float(score)))
                    percentage = lower_bound + (upper_bound - lower_bound) * min(1.0, score * 0.75)
                    confidence_scores.append(round(percentage, 1))
        else:
            # Final fallback
            top_indices = np.argsort(model_proba)[-3:][::-1]
            conditions = [self.label_encoder.inverse_transform([idx])[0] for idx in top_indices]
            confidence_scores = []
            for idx in top_indices:
                score = max(0.0, min(1.0, float(model_proba[idx])))
                percentage = lower_bound + (upper_bound - lower_bound) * min(1.0, score * 0.6)
                confidence_scores.append(round(percentage, 1))
        
        if not conditions:
            conditions = ["General consultation recommended"]
            confidence_scores = [50.0]
        
        # SAFETY CHECK: Ensure confidence scores stay in bounds
        confidence_scores = [
            round(min(upper_bound, max(lower_bound, float(score))), 1)
            for score in confidence_scores
        ]
        
        # Get recommendation
        top_condition = conditions[0].lower().strip()
        description = self.disease_descriptions.get(top_condition, "Consult with a healthcare professional for proper diagnosis.")
        precautions = self.disease_precautions.get(top_condition, [])
        
        recommendation = description
        if precautions:
            recommendation += f"\n\nPrecautions: {', '.join(precautions[:3])}"
        
        # Determine specialization
        specialization = self._get_specialization(extracted_symptoms, top_condition)
        
        # FINAL SAFETY CHECK: Get max confidence and validate one more time
        final_confidence = float(confidence_scores[0]) if confidence_scores else round((lower_bound + upper_bound) / 2, 1)
        
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        if duration_ms > 1000:
            print(f"[SymptomChecker] predict_from_text processed {num_symptoms} symptoms in {duration_ms:.1f} ms")

        return {
            "conditions": conditions,
            "recommendation": recommendation,
            "specialization": specialization,
            "confidence": final_confidence,
            "extracted_symptoms": extracted_symptoms
        }
    
    def _get_specialization(self, symptoms: List[str], disease: str) -> str:
        """Determine medical specialization based on symptoms and disease"""
        symptom_text = ' '.join([s.lower() for s in symptoms])
        disease_lower = disease.lower()
        
        # Check specialization mapping
        for keyword, spec in self.specialization_mapping.items():
            if keyword in symptom_text or keyword in disease_lower:
                return spec.capitalize()
        
        # Default mappings
        disease_spec_mapping = {
            'heart': 'Cardiology', 'cardiac': 'Cardiology', 'heart attack': 'Cardiology',
            'skin': 'Dermatology', 'rash': 'Dermatology',
            'stomach': 'Gastroenterology', 'abdominal': 'Gastroenterology', 'gerd': 'Gastroenterology',
            'headache': 'Neurology', 'neurological': 'Neurology', 'brain': 'Neurology', 'stroke': 'Neurology',
            'joint': 'Orthopedics', 'bone': 'Orthopedics', 'spondylosis': 'Orthopedics',
            'cough': 'Pulmonology', 'breathing': 'Pulmonology',
            'thyroid': 'Endocrinology', 'diabetes': 'Endocrinology', 'hypoglycemia': 'Endocrinology',
            'eye': 'Ophthalmology', 'vision': 'Ophthalmology',
            'ear': 'ENT', 'nose': 'ENT', 'throat': 'ENT',
            'malaria': 'General Medicine', 'typhoid': 'General Medicine', 'dengue': 'General Medicine'
        }
        
        for keyword, spec in disease_spec_mapping.items():
            if keyword in disease_lower:
                return spec
        
        return 'General Medicine'
