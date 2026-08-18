r"""
Clustering and Density Estimation: KMeans++, GMM (EM Algorithm), DBSCAN & Spectral Clustering.
"""

from typing import List, Optional, Tuple
import numpy as np


class KMeansPlusPlus:
    """K-Means Clustering with D^2 distance-weighted smart initialization."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, seed: int = 42) -> None:
        self.k = int(n_clusters)
        self.max_iter = int(max_iter)
        self.rng = np.random.RandomState(seed)
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "KMeansPlusPlus":
        X_mat = np.asarray(X, dtype=np.float64)
        n, d = X_mat.shape

        # Step 1: K-Means++ initialization
        centers = [X_mat[self.rng.choice(n)]]
        for _ in range(1, self.k):
            # Compute shortest distance from each point to existing centers: D(x)^2
            dists_sq = np.min([np.sum((X_mat - c) ** 2, axis=1) for c in centers], axis=0)
            probs = dists_sq / (np.sum(dists_sq) + 1e-12)
            next_center = X_mat[self.rng.choice(n, p=probs)]
            centers.append(next_center)

        centroids = np.array(centers)

        # Step 2: Lloyd's iteration
        for _ in range(self.max_iter):
            # Assignment step
            dists = np.stack([np.sum((X_mat - c) ** 2, axis=1) for c in centroids], axis=1)
            labels = np.argmin(dists, axis=1)

            # Update step
            new_centroids = np.array([
                np.mean(X_mat[labels == k], axis=0) if np.sum(labels == k) > 0 else centroids[k]
                for k in range(self.k)
            ])

            if np.allclose(centroids, new_centroids, atol=1e-5):
                break
            centroids = new_centroids

        self.cluster_centers_ = centroids
        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model is not fitted.")
        dists = np.stack([np.sum((X - c) ** 2, axis=1) for c in self.cluster_centers_], axis=1)
        return np.argmin(dists, axis=1)


class GaussianMixtureModel:
    """Gaussian Mixture Model estimated via exact Expectation-Maximization (EM)."""

    def __init__(self, n_components: int = 3, max_iter: int = 100, tol: float = 1e-4, seed: int = 42) -> None:
        self.k = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.rng = np.random.RandomState(seed)

        self.weights_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covariances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "GaussianMixtureModel":
        X_mat = np.asarray(X, dtype=np.float64)
        n, d = X_mat.shape

        # Initialize parameters via KMeans++ centers
        km_init = KMeansPlusPlus(n_clusters=self.k, max_iter=10, seed=42).fit(X_mat)
        self.weights_ = np.full(self.k, 1.0 / self.k)
        self.means_ = km_init.cluster_centers_.copy()
        self.covariances_ = np.array([np.eye(d) * (np.var(X_mat) + 1e-2) for _ in range(self.k)])

        log_lik_prev = -np.inf

        for _ in range(self.max_iter):
            # --- E-Step: Responsibilities gamma_{ik} ---
            resp = np.zeros((n, self.k))
            for k in range(self.k):
                diff = X_mat - self.means_[k]
                cov_k = self.covariances_[k] + 1e-4 * np.eye(d)
                try:
                    inv_cov = np.linalg.inv(cov_k)
                    det_cov = max(np.linalg.det(cov_k), 1e-12)
                except np.linalg.LinAlgError:
                    inv_cov = np.eye(d)
                    det_cov = 1.0

                mahal = np.sum(diff @ inv_cov * diff, axis=1)
                norm_const = 1.0 / np.sqrt(((2.0 * np.pi) ** d) * det_cov)
                resp[:, k] = self.weights_[k] * norm_const * np.exp(-0.5 * np.clip(mahal, 0, 100))

            resp_sum = np.sum(resp, axis=1, keepdims=True) + 1e-12
            gamma = resp / resp_sum

            # --- M-Step: Update parameters ---
            N_k = np.sum(gamma, axis=0) + 1e-12
            self.weights_ = N_k / n

            for k in range(self.k):
                self.means_[k] = np.sum(gamma[:, k:k+1] * X_mat, axis=0) / N_k[k]
                diff = X_mat - self.means_[k]
                self.covariances_[k] = (diff.T @ (gamma[:, k:k+1] * diff)) / N_k[k] + 1e-4 * np.eye(d)

            # Check log-likelihood convergence
            log_lik = float(np.sum(np.log(resp_sum)))
            if abs(log_lik - log_lik_prev) < self.tol:
                break
            log_lik_prev = log_lik

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        resp = np.zeros((n, self.k))
        for k in range(self.k):
            diff = X - self.means_[k]
            inv_cov = np.linalg.inv(self.covariances_[k])
            det_cov = max(np.linalg.det(self.covariances_[k]), 1e-12)
            mahal = np.sum(diff @ inv_cov * diff, axis=1)
            norm_const = 1.0 / np.sqrt(((2.0 * np.pi) ** d) * det_cov)
            resp[:, k] = self.weights_[k] * norm_const * np.exp(-0.5 * np.clip(mahal, 0, 100))

        return np.argmax(resp, axis=1)


class DBSCANClusterer:
    """Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.labels_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "DBSCANClusterer":
        X_mat = np.asarray(X, dtype=np.float64)
        n = len(X_mat)
        labels = np.full(n, -1, dtype=int) # -1 is noise
        cluster_id = 0

        # Pairwise distances
        dists = np.linalg.norm(X_mat[:, None, :] - X_mat[None, :, :], axis=-1)

        visited = np.zeros(n, dtype=bool)

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True

            neighbors = np.where(dists[i] <= self.eps)[0]
            if len(neighbors) < self.min_samples:
                labels[i] = -1
            else:
                labels[i] = cluster_id
                queue = list(neighbors[neighbors != i])
                while queue:
                    neighbor_node = queue.pop(0)
                    if not visited[neighbor_node]:
                        visited[neighbor_node] = True
                        sub_neighbors = np.where(dists[neighbor_node] <= self.eps)[0]
                        if len(sub_neighbors) >= self.min_samples:
                            queue.extend(list(sub_neighbors[~visited[sub_neighbors]]))

                    if labels[neighbor_node] == -1:
                        labels[neighbor_node] = cluster_id

                cluster_id += 1

        self.labels_ = labels
        return self


class SpectralClustering:
    """Spectral Clustering via Normalized Symmetric Graph Laplacian: L_sym = I - D^{-1/2} A D^{-1/2}."""

    def __init__(self, n_clusters: int = 2, gamma: float = 1.0) -> None:
        self.k = int(n_clusters)
        self.gamma = float(gamma)
        self.labels_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SpectralClustering":
        X_mat = np.asarray(X, dtype=np.float64)
        n = len(X_mat)

        # Step 1: Construct Affinity/Adjacency Matrix via Gaussian RBF
        dists_sq = np.sum((X_mat[:, None, :] - X_mat[None, :, :]) ** 2, axis=-1)
        A = np.exp(- self.gamma * dists_sq)
        np.fill_diagonal(A, 0.0)

        # Step 2: Degree Matrix D
        d_vec = np.sum(A, axis=1)
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d_vec, 1e-12))
        D_inv_sqrt = np.diag(d_inv_sqrt)

        # Step 3: Normalized Laplacian L_sym = I - D^{-1/2} A D^{-1/2}
        L_sym = np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt

        # Step 4: Smallest k eigenvectors
        eigenvals, eigenvecs = np.linalg.eigh(L_sym)
        # First k eigenvectors
        U = eigenvecs[:, :self.k]
        # Normalize rows to unit norm
        U_norm = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)

        # Step 5: Cluster row embeddings with KMeans++
        kmeans = KMeansPlusPlus(n_clusters=self.k).fit(U_norm)
        self.labels_ = kmeans.labels_
        return self
