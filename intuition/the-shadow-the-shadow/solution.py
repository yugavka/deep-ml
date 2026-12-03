import numpy as np

def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    return np.dot(arrow, direction) / sum(d ** 2 for d in direction) ** 0.5
