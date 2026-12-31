def read_bits(data, position, num_of_bits):
    """
    Prebere num_of_bits bitov od position naprej.

    Vrne prebrano vrednost in novo pozicijo.
    """
    value = 0
    for _ in range(num_of_bits):
        byte_index = position // 8
        shift = 7 - position % 8  # od leve proti desni

        bit = (data[byte_index] >> shift) & 1
        value = (value << 1) | bit
        position += 1

    return value, position


def decompress(data, value_bits):
    """
    Dekompresira en blok, ki ga stisne compress() v compress.c.

    value_bits je 8 za mikrofon in 16 za IMU.
    """
    position = 0

    # prva vrednost
    value, position = read_bits(data, position, value_bits)
    if value >= 2 ** (value_bits - 1):
        value -= 2**value_bits  # negativno število

    result = [value]

    while True:
        rule, position = read_bits(data, position, 2)

        if rule == 0:
            # 00 – razlike
            category, position = read_bits(data, position, 2)

            if category == 0:
                bit_count = 2
                max_difference = 2
            elif category == 1:
                bit_count = 3
                max_difference = 6
            elif category == 2:
                bit_count = 4
                max_difference = 14
            else:
                bit_count = 5
                max_difference = 30

            code, position = read_bits(data, position, bit_count)

            if code < 2 ** (bit_count - 1):
                difference = code - max_difference
            else:
                difference = code - 1

            result.append(result[-1] + difference)

        elif rule == 1:
            # 01 – ponovitve
            code, position = read_bits(data, position, 3)

            repetitions = code + 1
            for _ in range(repetitions):
                result.append(result[-1])

        elif rule == 2:
            # 10 – absolutno kodiranje
            sign, position = read_bits(data, position, 1)
            difference, position = read_bits(data, position, value_bits)

            if sign == 1:
                difference = -difference

            result.append(result[-1] + difference)

        else:
            # 11 – konec
            break

    return result
