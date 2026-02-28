import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.spatial.distance import pdist , squareform

class LandmarkProcessor(BaseEstimator, TransformerMixin):
    def __init__(self, wrist_index=0):
        self.wrist_index = wrist_index

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = np.array(X)
        
        # 1. Drop Z features
        # Assuming format is (x, y, z) blocks repeated for each landmark
        # We reshape to (N_samples, N_landmarks, 3) then take only x, y
        n_samples = data.shape[0]
        data = data.reshape(n_samples, -1, 3)
        data = data[:, :, :2]  # Keep only x, y (drop z)
        
        # 2. Subtract wrist from all landmarks
        # Get the wrist coordinates (N_samples, 1, 2)
        wrist = data[:, self.wrist_index:self.wrist_index+1, :]
        
        data = data - wrist
        

        data = np.delete(data, self.wrist_index, axis=1)
        
        return data.reshape(n_samples, -1)
    
    
    
    
class HandDistanceDirectionTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, "values"):
            X = X.values
        X = np.asarray(X)

        # Standardize shape to (n_samples, 21, 3)
        if X.ndim == 2 and X.shape[1] == 63:
            X_reshaped = X.reshape(-1, 21, 3)
        elif X.ndim == 3:
            X_reshaped = X
        else:
            raise ValueError(f"Unexpected shape {X.shape}")
        processed_data = []
        for hand in X_reshaped:

            hand_xy = hand[:, :2]
            euclidean_dists = pdist(hand_xy, metric='euclidean')

            wrist_y = hand[0, 1]
            wrist_x = hand[0 , 0]
            y_distances_from_wrist = hand[:, 1] - wrist_y 
            x_distance_from_wrist = hand[:, 0] - wrist_x 


            # 3. Combine both into one vector for PCA
            # Pairwise (210) + Y-Distances (21) = 231 features
            combined_vector = np.concatenate([euclidean_dists, np.sign(y_distances_from_wrist) , 
                                              np.sign(x_distance_from_wrist)])
                        
            processed_data.append(combined_vector)

        return np.array(processed_data)    