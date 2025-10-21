"""
Задача №5
Написать функция, которая принимает два целочисленных вектора одинаковой длины 
и возвращает среднеквадратическое отклонение двух векторов.
"""

import math

def rmse(v1, v2):
    if len(v1) != len(v2):
        raise ValueError("Векторы должны быть одинаковой длины")
    
    sum_squared_diff = 0
    for i in range(len(v1)):
        diff = v1[i] - v2[i]
        sum_squared_diff += diff * diff
    
    return math.sqrt(sum_squared_diff / len(v1))

v1 = [1, 2, 3, 4, 5]
v2 = [2, 3, 4, 5, 6]
print(rmse(v1, v2))

v3 = [0, 0, 0]
v4 = [1, 1, 1]
print(rmse(v3, v4))
