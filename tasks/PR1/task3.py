"""
Задача №3
Написать функцию, которая принимает положительное число и возвращает 
количество бит равных 1 в этом числе.
"""

def count_ones(n):
    count = 0
    while n > 0:
        if n & 1:
            count += 1
        n >>= 1
    return count

print(count_ones(5))
print(count_ones(7))
print(count_ones(8))
print(count_ones(15))
