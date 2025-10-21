"""
ПР3 Задача 7
Написать функцию, которая стандартизирует все значения тензор 
(отнять мат. ожидание и поделить на СКО)
"""

import numpy as np

def standardize_tensor(tensor):
    mean = np.mean(tensor)
    std = np.std(tensor)
    if std == 0:
        return tensor - mean
    return (tensor - mean) / std

tensor = np.random.rand(3, 4, 5)
print("Исходный тензор:")
print(tensor)
print(f"Среднее: {np.mean(tensor):.4f}")
print(f"СКО: {np.std(tensor):.4f}")

standardized = standardize_tensor(tensor)
print("\nСтандартизированный тензор:")
print(standardized)
print(f"Среднее: {np.mean(standardized):.4f}")
print(f"СКО: {np.std(standardized):.4f}")
