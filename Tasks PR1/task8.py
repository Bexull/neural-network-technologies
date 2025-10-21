"""
Задача №8
Написать функцию, принимающая 2 строки вида "xxx.xxx.xxx.xxx" 
представляющие ip-адрес и маску сети. 
Функция должна вернуть 2 строки: адрес сети и широковещательный адрес.
"""

def ip_to_int(ip_str):
    parts = ip_str.split('.')
    return int(parts[0]) * 256**3 + int(parts[1]) * 256**2 + int(parts[2]) * 256 + int(parts[3])

def int_to_ip(ip_int):
    return f"{ip_int // 256**3}.{(ip_int // 256**2) % 256}.{(ip_int // 256) % 256}.{ip_int % 256}"

def network_info(ip_str, mask_str):
    ip_int = ip_to_int(ip_str)
    mask_int = ip_to_int(mask_str)
    
    network_addr = ip_int & mask_int
    broadcast_addr = ip_int | (~mask_int & 0xFFFFFFFF)
    
    return int_to_ip(network_addr), int_to_ip(broadcast_addr)

ip = "192.168.1.100"
mask = "255.255.255.0"
network, broadcast = network_info(ip, mask)
print(f"IP: {ip}")
print(f"Маска: {mask}")
print(f"Адрес сети: {network}")
print(f"Широковещательный адрес: {broadcast}")
