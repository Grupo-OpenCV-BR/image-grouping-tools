import random
from .distance_functions import (
    euclidian_distance,
    cosine_distance,
    minkowski_distance,
    mahalanobis_distance,
)
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

functions = {
    "euclidian": euclidian_distance,
    "cosine": cosine_distance,
    "minkowski": minkowski_distance(5),
    "mahalanobis": mahalanobis_distance,
}


def get_n_diverse_images(points: dict, n: int, dist_type: str):
    labels, centers = apply_kmeans_algorithm(points, n)
    centers_idx = sample_images_by_center_distance(centers, points, labels)
    return centers_idx


def apply_k_center_algorithm(features: list, k: int, distance_function: str): #only for small datasets
    centers_idx = random.choice(range(len(features)))
    centers = [centers_idx]
    for _ in range(k - 1):
        max_distance = 0
        farthest_point_index = None
        for i, point in enumerate(features):
            min_distance_to_center = float("inf")
            for center_index in centers:
                distance = functions[distance_function](point, features[center_index])
                min_distance_to_center = min(min_distance_to_center, distance)
            if min_distance_to_center > max_distance:
                max_distance = min_distance_to_center
                farthest_point_index = i
        centers.append(farthest_point_index)
    return centers


def apply_kmeans_algorithm(features: list, k: int, random_state: int = 42):
    X = np.array(features)
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    kmeans.fit(X)
    return kmeans.labels_, kmeans.cluster_centers_


def sample_images_by_center_distance(centers, features, labels):
    X = np.array(features)
    closest_indices = []
    for i, center in enumerate(centers):
        cluster_indices = np.where(labels == i)[0]
        if len(cluster_indices) == 0:
            closest_indices.append(None)
            continue
        cluster_features = X[cluster_indices]
        # Compute distances using scikit-learn
        distances = pairwise_distances(cluster_features, center.reshape(1, -1))
        min_idx = cluster_indices[np.argmin(distances)]
        closest_indices.append(min_idx)
    return closest_indices

