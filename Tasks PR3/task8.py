"""
ПР3 Задача 8
Написать функцию, выделяющую часть матрицы фиксированного размера 
с центром в данном элементе (дополненное значением fill если необходимо)
"""

import numpy as np

def extract_patch(matrix, center_row, center_col, patch_height, patch_width, fill_value=0):
    matrix_height, matrix_width = matrix.shape
    
    start_row = center_row - patch_height // 2
    end_row = start_row + patch_height
    start_col = center_col - patch_width // 2
    end_col = start_col + patch_width
    
    patch = np.full((patch_height, patch_width), fill_value, dtype=matrix.dtype)
    
    for i in range(patch_height):
        for j in range(patch_width):
            matrix_i = start_row + i
            matrix_j = start_col + j
            
            if 0 <= matrix_i < matrix_height and 0 <= matrix_j < matrix_width:
                patch[i, j] = matrix[matrix_i, matrix_j]
    
    return patch

matrix = np.arange(25).reshape(5, 5)
print("Исходная матрица:")
print(matrix)

patch = extract_patch(matrix, 2, 2, 3, 3)
print("\nПатч 3x3 с центром в (2,2):")
print(patch)

patch2 = extract_patch(matrix, 0, 0, 3, 3, -1)
print("\nПатч 3x3 с центром в (0,0), заполнение -1:")
print(patch2)
