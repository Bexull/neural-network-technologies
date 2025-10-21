"""
Задача №4
Написать функцию, которая принимает положительное. 
Функция должна вернуть то, сколько раз необходимо перемножать цифры числа 
или результат перемножения, чтобы получилось число состоящее из одной цифры.
"""

def multiply_digits(n):
    count = 0
    while n >= 10:
        product = 1
        while n > 0:
            product *= n % 10
            n //= 10
        n = product
        count += 1
    return count

print(multiply_digits(39))
print(multiply_digits(4))
print(multiply_digits(999))
print(multiply_digits(123))
