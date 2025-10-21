"""
ПР3 Задача 9
Написать функцию, которая находит самое часто встречающееся число в каждой строке матрицы 
и возвращает массив этих значений
"""

import numpy as np
from collections import Counter

def most_frequent_in_rows(matrix):
    result = []
    for row in matrix:
        counter = Counter(row)
        most_common = counter.most_common(1)[0][0]
        result.append(most_common)
    return np.array(result)

matrix = np.array([[1, 2, 2, 3],
                   [4, 4, 4, 5],
                   [1, 1, 2, 1],
                   [7, 8, 9, 7]])

print("Исходная матрица:")
print(matrix)

most_frequent = most_frequent_in_rows(matrix)
print(f"\nНаиболее частые элементы в каждой строке: {most_frequent}")
