"""
Задача №9
Написать функцию, принимающая целое число n, задающее количество кубиков. 
Функция должна определить, можно ли из данного кол-ва кубиков построить пирамиду, 
то есть можно ли представить число n как 1^2+2^2+3^2+…+k^2. 
Если можно, то функция должна вернуть k, иначе строку "It is impossible".
"""

def pyramid_cubes(n):
    total = 0
    k = 1
    while total < n:
        total += k * k
        if total == n:
            return k
        k += 1
    return "It is impossible"

print(pyramid_cubes(1))
print(pyramid_cubes(5))
print(pyramid_cubes(14))
print(pyramid_cubes(30))
print(pyramid_cubes(100))
