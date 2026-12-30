import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:

        denom = np.sum(np.exp(z - np.max(z)))
        if denom != 0:
            return np.round(np.exp(z - np.max(z))/denom, 4)
        return np.array([])