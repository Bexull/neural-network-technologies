"""
ПР3 Задача 2
Написать функцию преобразовывающую вектор чисел в матрицу бинарных представлений.
"""

import numpy as np

def vector_to_binary_matrix(vector):
    max_bits = int(np.log2(np.max(vector))) + 1
    binary_matrix = np.zeros((len(vector), max_bits))
    
    for i, num in enumerate(vector):
        binary_str = format(int(num), f'0{max_bits}b')
        binary_matrix[i] = [int(bit) for bit in binary_str]
    
    return binary_matrix

vector = np.array([5, 10, 15, 3])
binary_matrix = vector_to_binary_matrix(vector)
print("Исходный вектор:", vector)
print("Бинарная матрица:")
print(binary_matrix)
