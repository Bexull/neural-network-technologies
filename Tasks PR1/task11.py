"""
Задача №11
Написать функцию, которая принимает двумерный массив M в первой колонке которой 
стоит буква латинского алфавита (данная буква обозначает принадлежность к классу) 
и вещественное число r, которое удовлетворяет условию 0<r<1. 
Функция должна разбить данный массив на 2 так, что количество строк в новых массивах 
пропорционально r и (r-1). Также, в каждом новом массиве, количество строк одного класса 
должно быть пропорционально количеству строк этого класса в исходном массиве.
"""

import numpy as np

def split_array(M, r):
    classes = {}
    for row in M:
        class_label = row[0]
        if class_label not in classes:
            classes[class_label] = []
        classes[class_label].append(row)
    
    array1 = []
    array2 = []
    
    for class_label, rows in classes.items():
        total_rows = len(rows)
        split_point = int(total_rows * r)
        
        array1.extend(rows[:split_point])
        array2.extend(rows[split_point:])
    
    return np.array(array1), np.array(array2)

M = np.array([
    ['a', 1, 2],
    ['a', 3, 4],
    ['b', 5, 6],
    ['b', 7, 8],
    ['c', 9, 10],
    ['c', 11, 12]
])

array1, array2 = split_array(M, 0.5)
print("Массив 1:")
print(array1)
print("\nМассив 2:")
print(array2)
