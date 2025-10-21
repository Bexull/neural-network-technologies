"""
ПР3 Задача 6
Написать функцию, которая возвращает тензор представляющий изображение круга 
с заданным цветом и радиусом в схеме rgb на черном фоне.
"""

import numpy as np

def create_circle_image(height, width, center_x, center_y, radius, color):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    for y in range(height):
        for x in range(width):
            distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            if distance <= radius:
                image[y, x] = color
    
    return image

circle_img = create_circle_image(100, 100, 50, 50, 30, [255, 0, 0])
print(f"Изображение круга: {circle_img.shape}")
print(f"Центр: (50, 50), Радиус: 30, Цвет: красный")
