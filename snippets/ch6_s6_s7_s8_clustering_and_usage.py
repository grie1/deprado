"""
Snippets 6.6, 6.7, 6.8 — Features Clustering Step + Calling Clustered MDI/MDA
Chapter 6: Feature Importance Analysis (p.88-90)

End-to-end example of the Clustered Feature Importance (CFI) pipeline:
1. Generate test data with informative, redundant, and noise features
2. Cluster features using ONC
3. Compute Clustered MDI
4. Compute Clustered MDA

Results show that CFI correctly:
- Identifies noise cluster (C_5) as essentially zero importance
- Assigns similar importance to all non-noise clusters
- Eliminates the substitution effects seen in standard MDI/MDA
"""
import numpy as np
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from ch6_s1_test_data_generator import getTestData
from ch4_s1_base_clustering import clusterKMeansBase
from ch6_s4_clustered_mdi import featImpMDI_Clustered
from ch6_s5_clustered_mda import featImpMDA_Clustered


# --- Snippet 6.6: Features Clustering Step ---
X, y = getTestData(40, 5, 30, 10000, sigmaStd=.1)
corr0, clstrs, silh = clusterKMeansBase(X.corr(), maxNumClusters=10,
                                         n_init=10)
sns.heatmap(corr0, cmap='viridis')

# --- Snippet 6.7: Calling Functions for Clustered MDI ---
clf = DecisionTreeClassifier(criterion='entropy', max_features=1,
                             class_weight='balanced', min_weight_fraction_leaf=0)
clf = BaggingClassifier(base_estimator=clf, n_estimators=1000,
                        max_features=1., max_samples=1., oob_score=False)
fit = clf.fit(X, y)
imp = featImpMDI_Clustered(fit, X.columns, clstrs)

# --- Snippet 6.8: Calling Functions for Clustered MDA ---
clf = DecisionTreeClassifier(criterion='entropy', max_features=1,
                             class_weight='balanced', min_weight_fraction_leaf=0)
clf = BaggingClassifier(base_estimator=clf, n_estimators=1000,
                        max_features=1., max_samples=1., oob_score=False)
imp = featImpMDA_Clustered(clf, X, y, clstrs, 10)
