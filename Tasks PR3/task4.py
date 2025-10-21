"""
ПР3 Задача 4
Написать функцию, которая заполняет матрицу с размерами (M,N) случайными числами 
распределенными по нормальному закону. Затем считает мат. ожидание и дисперсию для каждого 
из столбцов, а также строит для каждой строки стоит гистограмму значений 
(использовать функцию hist из модуля matplotlib.plot)
"""

import numpy as np
import matplotlib.pyplot as plt

def analyze_matrix(M, N):
    matrix = np.random.normal(0, 1, (M, N))
    
    means = np.mean(matrix, axis=0)
    variances = np.var(matrix, axis=0)
    
    print(f"Математические ожидания по столбцам: {means}")
    print(f"Дисперсии по столбцам: {variances}")
    
    for i in range(M):
        plt.figure(figsize=(8, 4))
        plt.hist(matrix[i], bins=20, alpha=0.7)
        plt.title(f'Гистограмма для строки {i+1}')
        plt.xlabel('Значение')
        plt.ylabel('Частота')
        plt.show()
    
    return matrix

matrix = analyze_matrix(5, 4)
print("\nМатрица:")
print(matrix)
