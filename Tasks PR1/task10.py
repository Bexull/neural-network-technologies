"""
Задача №10
Написать функцию, которая принимает положительное целое число n и определяющая 
является ли число n сбалансированным. Число является сбалансированным, 
если сумма цифр до средних цифр равна сумме цифр после средней цифры. 
Если число нечетное, то средняя цифра одна, если четное, то средних цифр две. 
При расчете, средние числа не участвуют.
"""

def is_balanced(n):
    digits = [int(d) for d in str(n)]
    length = len(digits)
    
    if length <= 2:
        return True
    
    if length % 2 == 1:
        mid = length // 2
        left_sum = sum(digits[:mid])
        right_sum = sum(digits[mid+1:])
    else:
        mid = length // 2
        left_sum = sum(digits[:mid])
        right_sum = sum(digits[mid:])
    
    return left_sum == right_sum

print(is_balanced(23441))
print(is_balanced(7))
print(is_balanced(1231))
print(is_balanced(123456))
print(is_balanced(12321))
