"""
ПР3 Задача 3
Написать функцию, которая возвращает все уникальные строки матрицы
"""

import numpy as np

def unique_rows(matrix):
    return np.unique(matrix, axis=0)

matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [1, 2, 3],
                   [7, 8, 9],
                   [4, 5, 6]])

unique = unique_rows(matrix)
print("Исходная матрица:")
print(matrix)
print("\nУникальные строки:")
print(unique)
