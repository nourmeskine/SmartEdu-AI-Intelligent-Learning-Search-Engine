from sklearn.cluster import KMeans
import numpy as np

class ClusterModel:

    def __init__(self, n_clusters=50):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=42)
        self.labels = None

    def fit(self, embeddings):
        """
        entraîne KMeans sur tous les embeddings
        """
        self.labels = self.model.fit_predict(np.array(embeddings))
        return self.labels

    def get_cluster(self, index):
        """
        retourne le cluster d'un chunk
        """
        return self.labels[index]