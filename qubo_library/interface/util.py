from scipy.sparse import coo_matrix
import numpy as np


def coo_str_to_dense(coo: str) -> np.matrix:
    """  Reads QUBO matrix in coo-string format and returns a dense numpy matrix.

    Parameters
    ----------
    coo : str
        coo string of QUBO.

    Returns
    -------
    np.matrix
        The QUBO matrix in numpy matrix format.
    """    
    
    lines = coo.splitlines()
    rows, cols, data = [], [], []

    for line in lines:

        row, col, value = line.split(" ")
        rows.append(int(row))
        cols.append(int(col))
        data.append(float(value))
    qubo = coo_matrix((data, (rows, cols)))
    Q = qubo.todense()
    
    return Q
