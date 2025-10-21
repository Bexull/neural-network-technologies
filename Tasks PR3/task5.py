"""
ПР3 Задача 5
Написать функцию, которая заполняет матрицу (M,N) в шахматном порядке заданными числами a и b.
"""

import numpy as np

def chess_matrix(M, N, a, b):
    matrix = np.zeros((M, N))
    for i in range(M):
        for j in range(N):
            if (i + j) % 2 == 0:
                matrix[i, j] = a
            else:
                matrix[i, j] = b
    return matrix

matrix = chess_matrix(4, 5, 1, 0)
print("Шахматная матрица 4x5:")
print(matrix)

matrix2 = chess_matrix(3, 3, 5, -5)
print("\nШахматная матрица 3x3:")
print(matrix2)
