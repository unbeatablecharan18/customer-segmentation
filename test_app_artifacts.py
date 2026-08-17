import sys
sys.path.insert(0, '.')
from pathlib import Path
from src.utils import load_pickle

print('=== STREAMLIT APP ARTIFACT LOADING TEST ===\n')

MODEL_PATH = Path("models/kmeans_model.pkl")
PIPELINE_PATH = Path("models/preprocessing_pipeline.pkl")
PROFILE_PATH = Path("models/cluster_profile.pkl")
FEATURES_PATH = Path("models/feature_names.pkl")

print('Checking file existence:')
print('  models/kmeans_model.pkl:', MODEL_PATH.exists())
print('  models/preprocessing_pipeline.pkl:', PIPELINE_PATH.exists())
print('  models/cluster_profile.pkl:', PROFILE_PATH.exists())
print('  models/feature_names.pkl:', FEATURES_PATH.exists())

try:
    print('\nLoading artifacts...')
    model = load_pickle(str(MODEL_PATH))
    pipeline = load_pickle(str(PIPELINE_PATH))
    profile = load_pickle(str(PROFILE_PATH))
    features = load_pickle(str(FEATURES_PATH))
    
    print('  ✓ Model loaded - n_clusters:', model.n_clusters)
    print('  ✓ Pipeline loaded - steps:', len(pipeline.steps))
    print('  ✓ Profile loaded - rows:', len(profile))
    print('  ✓ Features loaded:', features)
    
    print('\n=== ARTIFACT LOADING TEST: PASS ===')
    print('All required artifacts can be loaded successfully!')
    
except Exception as e:
    print(f'  ✗ Error loading artifacts: {e}')
    print('\n=== ARTIFACT LOADING TEST: FAIL ===')
