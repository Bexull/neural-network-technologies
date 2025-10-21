"""
ПР3 Задача 1
Дано множество из p матриц (n,n) и множество из p векторов (n,1). 
Написать функцию для рассчета суммы p произведений матриц (результат имеет размерность (n,1))
"""

import numpy as np

def matrix_vector_sum(matrices, vectors):
    result = np.zeros((matrices[0].shape[0], 1))
    for matrix, vector in zip(matrices, vectors):
        result += np.dot(matrix, vector)
    return result

matrices = [np.random.rand(3, 3) for _ in range(3)]
vectors = [np.random.rand(3, 1) for _ in range(3)]

result = matrix_vector_sum(matrices, vectors)
print("Результат:")
print(result)
