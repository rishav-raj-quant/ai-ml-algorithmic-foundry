r"""
Unit Tests for 02_unsupervised_learning suite.
"""

import numpy as np
import pytest

from unsupervised.dimensionality_reduction import PrincipalComponentAnalysis, KernelPCA, ExactTSNE
from unsupervised.clustering_density import KMeansPlusPlus, GaussianMixtureModel, DBSCANClusterer, SpectralClustering


def test_pca_and_kernel_pca():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 1, size=(50, 4))

    pca = PrincipalComponentAnalysis(n_components=2).fit(X)
    X_trans = pca.transform(X)
    assert X_trans.shape == (50, 2)
    assert len(pca.explained_variance_) == 2
    assert pca.explained_variance_[0] >= pca.explained_variance_[1]

    kpca = KernelPCA(n_components=2, gamma=0.1)
    X_ktrans = kpca.fit_transform(X)
    assert X_ktrans.shape == (50, 2)


def test_exact_tsne_embedding():
    rng = np.random.RandomState(42)
    # 2 distinct Gaussian clusters
    c1 = rng.normal(loc=[-5.0, -5.0], scale=0.5, size=(15, 2))
    c2 = rng.normal(loc=[5.0, 5.0], scale=0.5, size=(15, 2))
    X = np.vstack([c1, c2])

    tsne = ExactTSNE(n_components=2, perplexity=10.0, n_iter=100, random_state=42)
    Y = tsne.fit_transform(X)

    assert Y.shape == (30, 2)
    # Verify cluster separation in 2D embedding
    mean_1 = np.mean(Y[:15], axis=0)
    mean_2 = np.mean(Y[15:], axis=0)
    assert np.linalg.norm(mean_1 - mean_2) > 0.5


def test_kmeans_and_gmm():
    rng = np.random.RandomState(42)
    c1 = rng.normal(loc=[0.0, 0.0], scale=0.2, size=(30, 2))
    c2 = rng.normal(loc=[5.0, 5.0], scale=0.2, size=(30, 2))
    X = np.vstack([c1, c2])
    true_labels = np.array([0] * 30 + [1] * 30)

    # KMeans++
    km = KMeansPlusPlus(n_clusters=2).fit(X)
    pred_km = km.predict(X)
    acc_km = max(np.mean(pred_km == true_labels), np.mean(pred_km != true_labels))
    assert acc_km >= 0.95

    # GMM
    gmm = GaussianMixtureModel(n_components=2).fit(X)
    pred_gmm = gmm.predict(X)
    acc_gmm = max(np.mean(pred_gmm == true_labels), np.mean(pred_gmm != true_labels))
    assert acc_gmm >= 0.95


def test_dbscan_and_spectral_clustering():
    rng = np.random.RandomState(42)
    c1 = rng.normal(loc=[-4.0, 0.0], scale=0.2, size=(25, 2))
    c2 = rng.normal(loc=[4.0, 0.0], scale=0.2, size=(25, 2))
    X = np.vstack([c1, c2])

    db = DBSCANClusterer(eps=1.0, min_samples=3).fit(X)
    unique_labels = set(db.labels_) - {-1}
    assert len(unique_labels) == 2

    sc = SpectralClustering(n_clusters=2, gamma=0.5).fit(X)
    assert len(np.unique(sc.labels_)) == 2
