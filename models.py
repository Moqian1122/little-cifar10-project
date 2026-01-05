import numpy as np
from scipy import stats

class kNN(object):

    def __init__(self) -> None:
        pass

    def train(self, x: np.ndarray, t: np.ndarray) -> None:
        self.x_train = x
        self.t_train = t

    def predict(self, x: np.ndarray, k: int) -> np.ndarray:
        if x.ndim == 1:
            x = x.reshape(1, x.shape[0])
        distances = np.sqrt(np.sum(x**2, axis=1).reshape(x.shape[0], 1) + np.sum(self.x_train**2, axis=1).reshape(1, self.x_train.shape[0]) - 2*np.dot(x, self.x_train.T))
        # for each row, get the index of k nearest points to the new data point
        k_neighbors = self.t_train[np.argsort(distances, kind='quicksort', axis=1)[:,:k]]
        self.t_predict = stats.mode(k_neighbors, axis=1)[0]
        return self.t_predict
    
    def accuracy(self, t: np.ndarray) -> float:
        return np.sum(self.t_predict == t) / self.t_train.shape[0]

if __name__ == "__main__":
    pass