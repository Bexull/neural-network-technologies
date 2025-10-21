"""
Задача №1
Написать функцию на вход которой подается строка, состоящая из латинских букв. 
Функция должна вернуть количество гласных букв (a, e, i, o, u) в этой строке.
"""

def count_vowels(s):
    vowels = 'aeiou'
    count = 0
    for char in s.lower():
        if char in vowels:
            count += 1
    return count

print(count_vowels("Hello World"))
print(count_vowels("Programming"))
print(count_vowels("AEIOU"))
