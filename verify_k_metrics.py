import sys
sys.path.insert(0, '.')
from src.utils import load_pickle

print('=== K-SELECTION METRICS VERIFICATION ===\n')

metrics = load_pickle('models/kmeans_evaluation.pkl')
model = load_pickle('models/kmeans_model.pkl')

print('Trained K-Means model with n_clusters:', model.n_clusters)
print('\nAll K evaluation results (K=2 to K=10):')
print(metrics.to_string(index=False))

best_k_silhouette = metrics.loc[metrics['silhouette'].idxmax()]
print('\n=== OPTIMAL K SELECTION ===')
print('Best K (by silhouette score):', int(best_k_silhouette['k']))
print('  Silhouette Score:', round(best_k_silhouette['silhouette'], 3))
print('  Davies-Bouldin Index:', round(best_k_silhouette['davies_bouldin'], 3))
print('  Inertia:', round(best_k_silhouette['inertia'], 2))

print('\nExpected from training log:')
print('  Best K=6 (silhouette=0.452, Davies-Bouldin=0.747)')

print('\nVerification:')
print('  K value matches:', int(best_k_silhouette['k']) == 6)
print('  Silhouette score matches:', abs(best_k_silhouette['silhouette'] - 0.452) < 0.001)
print('  Davies-Bouldin matches:', abs(best_k_silhouette['davies_bouldin'] - 0.747) < 0.001)
