"""
Задача №6
Написать функцию, которая принимает список чисел и возвращает кортеж из двух элементов. 
Первый элемент кортежа – мат. ожидание, второй элемент – СКО. 
Запрещается использовать функции для расчета соответствующих характеристик.
"""

import math

def stats(numbers):
    n = len(numbers)
    if n == 0:
        return (0, 0)
    
    mean = sum(numbers) / n
    
    variance = 0
    for num in numbers:
        variance += (num - mean) ** 2
    variance /= n
    
    std_dev = math.sqrt(variance)
    
    return (mean, std_dev)

numbers = [1, 2, 3, 4, 5]
print(stats(numbers))

numbers2 = [10, 20, 30, 40, 50]
print(stats(numbers2))
