"""
ПР3 Задача 10
Дан трёхмерный массив, содержащий изображение, размера (height, width, numChannels), 
а также вектор длины numChannels. Написать функцию, которая складывает каналы изображения 
с указанными весами, и возвращает результат в виде матрицы размера (height, width)
"""

import numpy as np

def weighted_channel_sum(image, weights):
    height, width, num_channels = image.shape
    
    if len(weights) != num_channels:
        raise ValueError("Длина вектора весов должна совпадать с количеством каналов")
    
    result = np.zeros((height, width))
    
    for i in range(num_channels):
        result += image[:, :, i] * weights[i]
    
    return result

image = np.random.rand(4, 4, 3)
weights = np.array([0.3, 0.6, 0.1])

print("Исходное изображение (4x4x3):")
print("Канал 0:")
print(image[:, :, 0])
print("Канал 1:")
print(image[:, :, 1])
print("Канал 2:")
print(image[:, :, 2])

result = weighted_channel_sum(image, weights)
print(f"\nВзвешенная сумма каналов с весами {weights}:")
print(result)
