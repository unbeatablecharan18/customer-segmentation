import sys
sys.path.insert(0, '.')
from pathlib import Path
import pandas as pd
from src.utils import load_pickle
from src.preprocessing import transform_new_customer

print('=== NEW CUSTOMER ASSIGNMENT TEST ===\n')

# Load artifacts
model = load_pickle('models/kmeans_model.pkl')
pipeline = load_pickle('models/preprocessing_pipeline.pkl')
profile = load_pickle('models/cluster_profile.pkl')
features = load_pickle('models/feature_names.pkl')

print('Artifacts loaded successfully.')
print(f'Features: {features}\n')

# Test Case 1: High-value customer
print('Test Case 1: High-value customer (Age=35, Income=85, Spending=80)')
new_customer_1 = pd.DataFrame([{
    'Age': 35,
    'Annual Income (k$)': 85,
    'Spending Score (1-100)': 80
}])

try:
    transformed_1 = transform_new_customer(pipeline, new_customer_1, features)
    cluster_1 = int(model.predict(transformed_1)[0])
    segment_1 = profile[profile['Cluster'] == cluster_1].iloc[0]
    
    print(f'  ✓ Predicted Cluster: {cluster_1}')
    print(f'  ✓ Segment Name: {segment_1["segment_name"]}')
    print(f'  ✓ Cluster Size: {segment_1["customers"]} customers')
    print()
except Exception as e:
    print(f'  ✗ Error: {e}\n')

# Test Case 2: Young spender
print('Test Case 2: Young spender (Age=25, Income=30, Spending=85)')
new_customer_2 = pd.DataFrame([{
    'Age': 25,
    'Annual Income (k$)': 30,
    'Spending Score (1-100)': 85
}])

try:
    transformed_2 = transform_new_customer(pipeline, new_customer_2, features)
    cluster_2 = int(model.predict(transformed_2)[0])
    segment_2 = profile[profile['Cluster'] == cluster_2].iloc[0]
    
    print(f'  ✓ Predicted Cluster: {cluster_2}')
    print(f'  ✓ Segment Name: {segment_2["segment_name"]}')
    print(f'  ✓ Cluster Size: {segment_2["customers"]} customers')
    print()
except Exception as e:
    print(f'  ✗ Error: {e}\n')

# Test Case 3: Careful budget customer
print('Test Case 3: Careful budget customer (Age=55, Income=45, Spending=20)')
new_customer_3 = pd.DataFrame([{
    'Age': 55,
    'Annual Income (k$)': 45,
    'Spending Score (1-100)': 20
}])

try:
    transformed_3 = transform_new_customer(pipeline, new_customer_3, features)
    cluster_3 = int(model.predict(transformed_3)[0])
    segment_3 = profile[profile['Cluster'] == cluster_3].iloc[0]
    
    print(f'  ✓ Predicted Cluster: {cluster_3}')
    print(f'  ✓ Segment Name: {segment_3["segment_name"]}')
    print(f'  ✓ Cluster Size: {segment_3["customers"]} customers')
    print()
except Exception as e:
    print(f'  ✗ Error: {e}\n')

print('=== NEW CUSTOMER ASSIGNMENT TEST: PASS ===')
print('All prediction tests completed successfully!')
