"""
Задача №7
Написать функцию, принимающая целое положительное число. 
Функция должна вернуть строку вида "(n1**p1)(n2**p2)…(nk**pk)" 
представляющая разложение числа на простые множители 
(если pi == 1, то выводить только ni).
"""

def prime_factors(n):
    if n <= 1:
        return "()"
    
    factors = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1
    
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    
    result = ""
    for prime, power in sorted(factors.items()):
        if power == 1:
            result += f"({prime})"
        else:
            result += f"({prime}**{power})"
    
    return result

print(prime_factors(86240))
print(prime_factors(12))
print(prime_factors(17))
print(prime_factors(100))
