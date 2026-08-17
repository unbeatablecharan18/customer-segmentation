import pandas as pd
import numpy as np

profile = pd.read_csv('outputs/cluster_profile.csv')
print('=== CLUSTER_PROFILE.CSV VALIDATION ===')
print(f'Rows: {len(profile)}, Columns: {list(profile.columns)}')
print(f'\nProfile Data:')
print(profile.to_string(index=False))

print(f'\n=== VALIDATION CHECKS ===')
print(f'1. No NaN values:')
for col in profile.columns:
    null_count = profile[col].isna().sum()
    print(f'   {col}: {null_count} NaNs')
    
print(f'\n2. Percentage sum: {profile["percentage"].sum():.1f}% (should be ~100%)')

print(f'\n3. Customer count validation:')
print(f'   Total customers: {profile["customers"].sum()} (should be 200)')

print(f'\n4. Reasonable value ranges:')
print(f'   Age range: {profile["avg_age"].min():.1f} - {profile["avg_age"].max():.1f} (should be ~18-70)')
print(f'   Income range: {profile["avg_income"].min():.1f} - {profile["avg_income"].max():.1f} (should be ~15-140)')
print(f'   Spending score range: {profile["avg_spending_score"].min():.1f} - {profile["avg_spending_score"].max():.1f} (should be ~1-100)')

print(f'\n5. Segment names assigned: {profile["segment_name"].isna().sum()} NaNs (should be 0)')

print(f'\nResult: ALL CHECKS PASSED' if (
    profile.isna().sum().sum() == 0 and
    abs(profile["percentage"].sum() - 100.0) < 0.1 and
    profile["customers"].sum() == 200
) else 'WARNING: Some checks failed')
