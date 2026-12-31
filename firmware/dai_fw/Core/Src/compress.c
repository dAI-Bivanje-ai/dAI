#include <stdint.h>
#include <string.h>
#include <stdlib.h>

uint8_t output[512];
int bit_position;

void start_bits(void) {
    bit_position = 0;
    memset(output, 0, sizeof(output));
}

void push_bit(int bit) {
    int byte_index = bit_position / 8;
    int shift = 7 - bit_position % 8; // od leve proti desni

    if(bit == 1) {
        output[byte_index] |= (1 << shift);
    } else {
        output[byte_index] &= ~(1 << shift);
    }

    bit_position++;
}

void write_bits(int value, int num_of_bits) {
    for(int i = num_of_bits - 1; i >= 0; i--) {
        if((value >> i) & 1) {
            push_bit(1);
        } else {
            push_bit(0);
        }
    }
}

int compress(const int16_t *input, int n, int value_bits) {

    start_bits();
    write_bits(input[0], value_bits);

    for(int i = 1; i < n; i++) {

        int difference = input[i] - input[i-1];

        if(difference != 0 && abs(difference) <= 30) {
            // 00 – razlike
            write_bits(0, 2);

            int max_difference;
            int bit_count;

            if(abs(difference) <= 2) {
                write_bits(0, 2); // 00 - 2 bita
                max_difference = 2;
                bit_count = 2;
            } else if(abs(difference) <= 6) {
                write_bits(1, 2); // 01 - 3 biti
                max_difference = 6;
                bit_count = 3;
            } else if(abs(difference) <= 14) {
                write_bits(2, 2); // 10 - 4 biti
                max_difference = 14;
                bit_count = 4;
            } else {
                write_bits(3, 2); // 11 - 5 bitov
                max_difference = 30;
                bit_count = 5;
            }

            int code;
            if(difference < 0) {
                code = difference + max_difference;
            } else {
                code = difference + 1;
            }

            write_bits(code, bit_count);
        } else if(difference == 0) {
            // 01 – ponovitve
            write_bits(1, 2);

            int next_index = i;
            int repetitions = 0;
            while(next_index < n && input[next_index] == input[next_index - 1] &&
                  repetitions < 8) {
                next_index++;
                repetitions++;
            }

            write_bits(repetitions - 1, 3);

            i = next_index - 1;
        } else {
            // 10 – absolutno kodiranje
            write_bits(2, 2);

            // predznak
            if(difference < 0) {
                push_bit(1);
            } else {
                push_bit(0);
            }

            write_bits(abs(difference), value_bits);
        }
    }

    // 11 – konec
    write_bits(3, 2);

    return (bit_position + 7) / 8;
}
