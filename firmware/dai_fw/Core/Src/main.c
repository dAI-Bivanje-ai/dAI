/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : main.c
 * @brief          : Main program body
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2026 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "cmsis_os.h"
#include "portmacro.h"
#include "projdefs.h"
#include "stm32f4xx_hal_gpio.h"
#include "usb_device.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "FreeRTOS.h"
#include "compress.h"
#include "queue.h"
#include "stream_buffer.h"
#include "task.h"
#include "usbd_cdc_if.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
typedef struct {
    uint8_t sensor;
    int16_t x, y, z;
    uint32_t time_ms;
} imu_sample_t;
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define MIC_BLOCK 80     // stevilo vzorcev zvoka v 10 ms (8000 na sekundo)
#define MIC_GAIN 7.8125f // ojacanje

// en blok zvoka gre v vrsto - 10 ms, 1 bajt na vzorec
typedef struct {
    int8_t samples[MIC_BLOCK];
} mic_block_t;

#define PACKET_MAX 1203 // 3 bajti glave + najvec 2 * 600

typedef struct {
    uint16_t len; // koliko bajtov v data je zares uporabljenih
    uint8_t data[PACKET_MAX];
} usb_msg_t;

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
I2C_HandleTypeDef hi2c1;

I2S_HandleTypeDef hi2s2;
DMA_HandleTypeDef hdma_spi2_rx;

SPI_HandleTypeDef hspi1;

/* Definitions for defaultTask */
osThreadId_t defaultTaskHandle;
const osThreadAttr_t defaultTask_attributes = {
    .name = "defaultTask",
    .stack_size = 128 * 4,
    .priority = (osPriority_t)osPriorityNormal,
};
/* USER CODE BEGIN PV */
TaskHandle_t imu_task_handle;
uint8_t gyro_id;

int16_t gyro_xyz[3];
uint32_t gyro_irq_count;     // wake upi, ki so nastali zaradi prekinitev
uint32_t gyro_timeout_count; // wake upi, ki so nastali zaradi timeouta (mogli
                             // bi bit 0)
uint8_t acc_id;
uint8_t mag_mode; // spodnja bita 11 = magnetometer spi
int16_t acc_xyz[3];
uint32_t acc_count;

QueueHandle_t imu_queue;
uint32_t imu_dropped;
uint32_t packet_gyro_count;
uint32_t packet_acc_count;

int16_t gyro_buf[32][3];
uint8_t payload[600];
usb_msg_t packet; // paket, ki ga sestavlja PacketTask
usb_msg_t tx_msg; // paket, ki ga UsbTxTask posilja
uint32_t usb_dropped;
uint8_t packet_counter;
volatile uint8_t streaming;   // 1 = PC zeli podatke
volatile uint8_t gyro_on = 1; // 0 = senzorja ne posiljamo na PC
volatile uint8_t accel_on = 1;
volatile uint8_t mic_on = 1;
uint32_t usb_busy_count; // paketi, ki niso bili poslani

int16_t acc_buf[32][3];

TaskHandle_t mic_task_handle;
TaskHandle_t usb_tx_task_handle;
uint16_t pdm_buf[2 * 640];  // DMA pise v krogu - 2 polovici po 10 ms
volatile uint8_t mic_half;  // katera polovica je pripravljena 0 al 1
uint32_t mic_block_count;   // obdelane polovice - 100 na s
uint32_t mic_overrun_count; // ce mictask zamudi

float mic_pcm[MIC_BLOCK]; // zadnjih 10 ms zvoka, od -1 do 1
float mic_peak;           // najvecja absolutna vrednost v mic_pcm

StreamBufferHandle_t cmd_stream;
QueueHandle_t mic_queue; // bloki zvoka cakajo na PacketTask
QueueHandle_t usb_queue;
uint32_t mic_dropped; // bloki ki niso prisli v vrsto krje polna

int8_t mic_buf[4 * MIC_BLOCK]; // zvok za en paket - najvec 4 bloki
volatile uint8_t compression_on = 0;
int16_t mic_input[320];
int16_t imu_input[32 * 3]; // vsi x, potem vsi y, potem vsi z
uint32_t packet_mic_count;     // vzorci poslani  v pakete - 8000 na sekundo

uint32_t cmd_byte_count;
char last_cmd[64]; // zadnji cel ukaz, za preverjanje v gdb
//
volatile uint8_t recording; // flag za gledanje ali snemamo na OpenLog ali ne

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_DMA_Init(void);
static void MX_I2C1_Init(void);
static void MX_I2S2_Init(void);
static void MX_SPI1_Init(void);
void StartDefaultTask(void *argument);

/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
void gyro_write(uint8_t reg, uint8_t value) {
    uint8_t arr[2] = {reg, value};
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_RESET);
    HAL_SPI_Transmit(&hspi1, arr, 2, 10);
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_SET);
}

uint8_t gyro_read(uint8_t reg) {
    uint8_t to_send = reg | 0x80; // bit 7 = 1 means read
    uint8_t val = 0;
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_RESET);

    HAL_SPI_Transmit(&hspi1, &to_send, 1, 10);
    HAL_SPI_Receive(&hspi1, &val, 1, 10);

    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_SET);

    return val;
}

void gyro_read_xyz(void) {
    uint8_t reg;

    uint8_t data[6];
    // branje z auto-increment, začnemo pri OUT_X_L (0x28)
    reg = 0b11101000;
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_RESET);
    HAL_SPI_Transmit(&hspi1, &reg, 1, 10);
    HAL_SPI_Receive(&hspi1, data, 6, 10);
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_SET);

    // polovica, da se ujema z originalnim firmwarom
    gyro_xyz[0] = (int16_t)((data[1] << 8) | data[0]) / 2;
    gyro_xyz[1] = (int16_t)((data[3] << 8) | data[2]) / 2;
    gyro_xyz[2] = (int16_t)((data[5] << 8) | data[4]) / 2;
}

void acc_write(uint8_t reg, uint8_t value) {
    HAL_I2C_Mem_Write(&hi2c1, 0x19 << 1, reg, I2C_MEMADD_SIZE_8BIT, &value, 1,
                      10);
}

uint8_t acc_read(uint8_t reg) {
    uint8_t val = 0;
    HAL_I2C_Mem_Read(&hi2c1, 0x19 << 1, reg, I2C_MEMADD_SIZE_8BIT, &val, 1, 10);
    return val;
}

// magnetometer je v istem cipu kot pospeskomer, ima pa svoj I2C naslov
void mag_write(uint8_t reg, uint8_t value) {
    HAL_I2C_Mem_Write(&hi2c1, 0x1E << 1, reg, I2C_MEMADD_SIZE_8BIT, &value, 1,
                      10);
}

uint8_t mag_read(uint8_t reg) {
    uint8_t val = 0;
    HAL_I2C_Mem_Read(&hi2c1, 0x1E << 1, reg, I2C_MEMADD_SIZE_8BIT, &val, 1, 10);
    return val;
}

uint8_t acc_read_xyz(void) {
    uint8_t data[7];

    uint8_t reg =
        0x27 | 0x80; // če je msb bit nastavljen na 1, pomeni auto-increment
    uint8_t device_address = 0x19;
    uint8_t addr_adj = device_address << 1;

    HAL_I2C_Mem_Read(&hi2c1, addr_adj, reg, I2C_MEMADD_SIZE_8BIT, data, 7, 10);

    if(data[0] & 0x08) {
        acc_xyz[0] = (int16_t)((data[2] << 8) | data[1]);
        acc_xyz[1] = (int16_t)((data[4] << 8) | data[3]);
        acc_xyz[2] = (int16_t)((data[6] << 8) | data[5]);

        acc_count += 1;
        return 1;
    }
    return 0;
}

void ImuTask(void *params) {

    __HAL_SPI_ENABLE(&hspi1);
    gyro_id = gyro_read(0x0F);
    gyro_write(0x23, 0x80);
    gyro_write(0x22, 0x08);
    gyro_write(0x20, 0x0F);

    gyro_read_xyz();

    acc_id = acc_read(0x0F);
    acc_write(0x23, 0x88);
    acc_write(0x20, 0x47);

    mag_write(0x60, 0x03); // magnetometra ne rabimo, spi (LSM303AGR)
    mag_mode = mag_read(0x60);

    TickType_t last_acc = xTaskGetTickCount();

    for(;;) {
        if(ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20)) > 0) {
            gyro_irq_count++;
        } else {
            gyro_timeout_count++;
        }
        gyro_read_xyz();
        imu_sample_t g;
        g.sensor = 1;
        g.x = gyro_xyz[0];
        g.y = gyro_xyz[1];
        g.z = gyro_xyz[2];

        g.time_ms = xTaskGetTickCount();

        if(xQueueSend(imu_queue, &g, 0) != pdPASS) {
            imu_dropped += 1;
        }

        if(xTaskGetTickCount() - last_acc >= pdMS_TO_TICKS(40)) {
            last_acc += pdMS_TO_TICKS(40);
            if(acc_read_xyz()) {
                imu_sample_t a;
                a.sensor = 2;
                a.x = acc_xyz[0];
                a.y = acc_xyz[1];
                a.z = acc_xyz[2];
                a.time_ms = xTaskGetTickCount();

                if(xQueueSend(imu_queue, &a, 0) != pdPASS) {
                    imu_dropped += 1;
                }
            }
        }
    }
}

// Cascaded Integrator–Comb filter 3. reda - 128 PDM bitov je 1 vzorec zvoka
// vzame 128 1/0 pogleda kerih je vec in nardi stevilko ce jih je pol pol je 0
// pride 1.024.000 bitov na sekundo, ven gre 8000 vzorcev na sekundo
float mic_cic(const uint16_t *pdm) {
    // integrator - 3 tekoce vsote
    static uint32_t integ[3];
    // vrednost iz prejsnjega klica
    static uint32_t comb[3];

    for(int w = 0; w < 8; w++) {
        for(int bit = 15; bit >= 0; bit--) { // najvisji bit je najstarejsi
            integ[0] += ((pdm[w] >> bit) & 1) * 2 - 1; // 1 -> +1, 0 -> -1
            integ[1] += integ[0];
            integ[2] += integ[1];
        }
    }

    // odstejemo prejsnje stanje, da ostane samo novo
    uint32_t v = integ[2];
    for(int k = 0; k < 3; k++) {
        uint32_t prev = comb[k];
        comb[k] = v;
        v -= prev;
    }
    return (float)(int32_t)v / 2097152.0f; // 128^3 - na -1 1
}

// 640 besed PDM v 80 vzorcev zvoka na 10sec
// pulse density modulation v pulse code modulation - iz gostote enk v stevilke
void mic_pdm_to_pcm(const uint16_t *pdm, float *pcm) {
    static float prev_x, prev_y;

    for(int n = 0; n < MIC_BLOCK; n++) {
        float x = mic_cic(&pdm[n * 8]) * MIC_GAIN;

        // odstranimo stalni zamik mikrofona, da je tisina na 0
        float y = x - prev_x + 0.995f * prev_y;
        prev_x = x;
        prev_y = y;
        pcm[n] = y;
    }
}

// A-law - vzorec zvoka stisne na 1 bajt
// Python ga dekodira v src/preprocessing/alaw.py
int8_t alaw_encode(float x) {
    // iz -1 do 1 na 16-bitno obmocje
    int32_t v = (int32_t)(x * 32768.0f);
    int32_t velikost = v < 0 ? -v : v; // velikost brez predznaka
    if(velikost > 32767) {
        velikost = 32767;
    }

    // v katerem od 8 obmocij glasnosti je vzorec - velikosti 255, 511, 1023,
    // ... 32767 - razlicni koraki
    int32_t segment = 0;
    // povecuje segment dokler vzorec ne pade v pravo obmocje
    while(velikost > (256 << segment) - 1) {
        segment++;
    }

    // znotraj obmocja ostanejo samo 4 biti
    int32_t shift =
        segment == 0 ? 4 : segment + 3; // koliko spodnjih bitov zavrzemo
    // zlozi obmocje v zgornje 4 bite in korak v spodnje 4
    int32_t code = (segment << 4) | ((velikost >> shift) & 0x0F);

    return (int8_t)(v < 0 ? -code : code);
}

void MicTask(void *params) {
    // PDM buffer - buf z zapisom v obliki 0 1
    // 10 ms PDM podatkov (640 * 16 bitov pri 1.024 MHz)
    if(HAL_I2S_Receive_DMA(&hi2s2, pdm_buf, 2 * 640) != HAL_OK) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        vTaskDelete(NULL);
    }

    for(;;) {
        // dma zbudi task vsakih 10 ms
        if(ulTaskNotifyTake(pdTRUE, portMAX_DELAY) > 1) {
            mic_overrun_count++;
        }
        // 640 - polovica velikosti DMA
        const uint16_t *pdm = &pdm_buf[mic_half * 640];
        // bite iz mikrofona pretvorimo v zvok
        mic_pdm_to_pcm(pdm, mic_pcm);

        // poiscemo najglasnejsi vzorec v bloku
        float peak = 0;
        for(int i = 0; i < MIC_BLOCK; i++) {
            if(fabsf(mic_pcm[i]) > peak) { // fabsf - absolutna vrednost
                peak = fabsf(mic_pcm[i]);
            }
        }

        // stisnemo blok in ga damo v vrsto za PacketTask
        mic_block_t block;
        for(int i = 0; i < MIC_BLOCK; i++) {
            block.samples[i] = alaw_encode(mic_pcm[i]);
        }
        if(xQueueSend(mic_queue, &block, 0) != pdPASS) {
            mic_dropped++;
        }

        mic_peak = peak;

        mic_block_count++;
    }
}

// enako kot crc16_compute v data_logger.py
uint16_t crc16(const uint8_t *data, uint16_t n) {
    uint16_t crc = 0xFFFF;

    for(int i = 0; i < n; i++) {
        crc ^= data[i];
        for(int bit = 0; bit < 8; bit++) {
            if(crc & 1) {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc = crc >> 1;
            }
        }
    }
    return crc;
}

// vsak nov pritisk modrega gumba vklopi ali izklopi snemanje
void check_button(void) {
    static uint8_t was_pressed = 0; // static, da si zapomni prejsnji klic
    uint8_t pressed = HAL_GPIO_ReadPin(GPIOA, GPIO_PIN_0);

    if(pressed == 1 && was_pressed == 0) {
        if(recording == 0) {
            recording = 1;
            HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET);
        } else {
            recording = 0;
            HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_RESET);
        }
    }
    was_pressed = pressed;
}

// x y z x y z -> x x y y z z, da so sosednje vrednosti podobne
void order_by_axis(int16_t samples[][3], int n) {
    int index = 0;

    for(int axis = 0; axis < 3; axis++) {
        for(int i = 0; i < n; i++) {
            imu_input[index] = samples[i][axis];
            index++;
        }
    }
}

void PacketTask(void *params) {
    TickType_t last_wake = xTaskGetTickCount();

    // zunaj zanke, ker se vzorci nabirajo vec krogov
    uint16_t gyro_n = 0;
    uint16_t acc_n = 0;
    uint8_t imu_rounds = 0;

    for(;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(20));
        check_button();

        imu_sample_t s;

        // najvec 32 vzorcev skupaj, da tabeli in payload ne gredo cez rob
        while(gyro_n + acc_n < 32) {
            if(xQueueReceive(imu_queue, &s, 0) != pdPASS) {
                break; // vrsta je prazna
            }

            if(s.sensor == 1) {
                gyro_buf[gyro_n][0] = s.x;
                gyro_buf[gyro_n][1] = s.y;
                gyro_buf[gyro_n][2] = s.z;
                gyro_n++;
                packet_gyro_count++;
            } else if(s.sensor == 2) {
                acc_buf[acc_n][0] = s.x;
                acc_buf[acc_n][1] = s.y;
                acc_buf[acc_n][2] = s.z;
                acc_n++;
                packet_acc_count++;
            }
        }

        uint8_t send_imu = 0;
        if(compression_on == 1) {
            // vzorce nabiramo 5 krogov (100 ms), potem jih posljemo
            imu_rounds++;
            if(imu_rounds == 5) {
                send_imu = 1;
            }
        } else {
            // brez kompresije jih posljemo vsak krog
            send_imu = 1;
        }

        uint16_t len = 6; // prvih 6 bajtov je za cas in velikost
        if(send_imu == 1 && gyro_n > 0 && gyro_on == 1) {
            const void *data = gyro_buf;
            uint16_t data_size = gyro_n * 6; // x, y, z po 2 bajta
            uint8_t compressed = 0;

            if(compression_on == 1) {
                order_by_axis(gyro_buf, gyro_n);
                int compressed_size = compress(imu_input, gyro_n * 3, 16);

                // ce stiskanje ne pomaga, posljemo surove vzorce
                if(compressed_size < data_size) {
                    data = output;
                    data_size = compressed_size;
                    compressed = 1;
                }
            }

            uint16_t size_field = data_size - 1;

            payload[len] = 1; // id: GYRO
            len++;
            payload[len] = size_field & 0xFF; // spodnji bajt
            len++;
            payload[len] = size_field >> 8; // zgornji bajt
            len++;
            payload[len] = compressed; // 0 = surovo, 1 = stisnjeno
            len++;

            memcpy(&payload[len], data, data_size);
            len += data_size;
        }

        if(send_imu == 1 && acc_n > 0 && accel_on == 1) {
            const void *data = acc_buf;
            uint16_t data_size = acc_n * 6; // x, y, z po 2 bajta
            uint8_t compressed = 0;

            if(compression_on == 1) {
                order_by_axis(acc_buf, acc_n);
                int compressed_size = compress(imu_input, acc_n * 3, 16);

                // ce stiskanje ne pomaga, posljemo surove vzorce
                if(compressed_size < data_size) {
                    data = output;
                    data_size = compressed_size;
                    compressed = 1;
                }
            }

            uint16_t size_field = data_size - 1;

            payload[len] = 2; // id: ACC
            len++;
            payload[len] = size_field & 0xFF;
            len++;
            payload[len] = size_field >> 8;
            len++;
            payload[len] = compressed;
            len++;

            memcpy(&payload[len], data, data_size);
            len += data_size;
        }

        // poslano, zacnemo nabirati znova
        if(send_imu == 1) {
            gyro_n = 0;
            acc_n = 0;
            imu_rounds = 0;
        }

        // iz vrste vzamemo bloke zvoka obicajno 2 na paket (20 ms)
        // najvec 4 da mic_buf in payload ne gresta cez rob
        uint16_t mic_n = 0;
        for(int i = 0; i < 4; i++) {
            if(xQueueReceive(mic_queue, &mic_buf[mic_n], 0) != pdPASS) {
                break; // vrsta je prazna
            }
            mic_n += MIC_BLOCK;
            packet_mic_count += MIC_BLOCK;
        }

        if(mic_n > 0 && mic_on == 1) {
            const void *data = mic_buf;
            uint16_t data_size = mic_n; // 1 bajt na vzorec
            uint8_t compressed = 0;

            if(compression_on == 1) {
                // compress() sprejme int16_t
                for(int i = 0; i < mic_n; i++) {
                    mic_input[i] = mic_buf[i];
                }

                int compressed_size = compress(mic_input, mic_n, 8);

                // ce stiskanje ne pomaga, posljemo surove vzorce
                if(compressed_size < mic_n) {
                    data = output;
                    data_size = compressed_size;
                    compressed = 1;
                }
            }

            uint16_t size_field = data_size - 1;

            payload[len] = 4; // id: MIC
            len++;
            payload[len] = size_field & 0xFF; // spodnji bajt
            len++;
            payload[len] = size_field >> 8; // zgornji bajt
            len++;
            payload[len] = compressed; // 0 = surovo, 1 = stisnjeno
            len++;

            memcpy(&payload[len], data, data_size);
            len += data_size;
        }

        if(len > 6 && streaming == 1) {
            uint32_t time_ms = xTaskGetTickCount();
            uint16_t size_field = len - 6 - 1; // samo chunki, brez casa

            memcpy(&payload[0], &time_ms, 4);
            memcpy(&payload[4], &size_field, 2);

            uint16_t crc = crc16(payload, len);
            memcpy(&payload[len], &crc, 2);
            len += 2;

            packet.data[0] = 0xFF;
            packet.data[1] = 0xFF;
            packet.data[2] = packet_counter;
            packet.len = 3; // indeks naslednjega prostega bajta

            for(int i = 0; i < len; i++) {
                if(payload[i] == 0xFF || payload[i] == 0xFE) {
                    packet.data[packet.len] = 0xFE;
                    packet.len++;
                    packet.data[packet.len] = payload[i] ^ 0xFE;
                    packet.len++;
                } else {
                    packet.data[packet.len] = payload[i];
                    packet.len++;
                }
            }

            if(xQueueSend(usb_queue, &packet, 0) != pdPASS) {
                usb_dropped++;
            }

            packet_counter++;
            if(packet_counter > 253) {
                packet_counter = 0;
            }
        }
    }
}

// edini task, ki posilja po USB
void UsbTxTask(void *params) {
    for(;;) {
        xQueueReceive(usb_queue, &tx_msg, portMAX_DELAY);
        ulTaskNotifyTake(pdTRUE, 0); // pobrisemo staro obvestilo
        if(CDC_Transmit_FS(tx_msg.data, tx_msg.len) == USBD_OK) {
            ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));
        } else {
            usb_busy_count++;
        }
    }
}

// odgovor na ukaz - med streamom ga ne posljemo, da se ne pomesa s paketi
void send_reply(const char *text) {
    static usb_msg_t reply; // static, ker je prevelik za sklad CmdTask

    if(streaming == 1) {
        return;
    }
    reply.len = strlen(text);
    memcpy(reply.data, text, reply.len);
    xQueueSend(usb_queue, &reply, pdMS_TO_TICKS(20));
}

void CmdTask(void *params) {
    uint8_t byte;

    char line[64];
    uint8_t len = 0;
    for(;;) {
        xStreamBufferReceive(cmd_stream, &byte, 1, portMAX_DELAY);
        cmd_byte_count++;
        if(byte == '\n') {
            line[len] = '\0'; // konec besedila
            strcpy(last_cmd, line);

            if(strcmp(line, "STREAM") == 0) {
                send_reply("OK: Streaming started\r\n");
                streaming = 1;
            } else if(strcmp(line, "OFF") == 0) {
                streaming = 0;
                send_reply("OK: Streaming stopped\r\n");
            } else if(strcmp(line, "CONFIG gyro 1") == 0) {
                gyro_on = 1;
                send_reply("OK: Gyroscope enabled\r\n");
            } else if(strcmp(line, "CONFIG gyro 0") == 0) {
                gyro_on = 0;
                send_reply("OK: Gyroscope disabled\r\n");
            } else if(strcmp(line, "CONFIG accel 1") == 0) {
                accel_on = 1;
                send_reply("OK: Accelerometer enabled\r\n");
            } else if(strcmp(line, "CONFIG accel 0") == 0) {
                accel_on = 0;
                send_reply("OK: Accelerometer disabled\r\n");
            } else if(strcmp(line, "CONFIG mic 1") == 0) {
                mic_on = 1;
                send_reply("OK: Microphone enabled\r\n");
            } else if(strcmp(line, "CONFIG mic 0") == 0) {
                mic_on = 0;
                send_reply("OK: Microphone disabled\r\n");
            } else if(strcmp(line, "CONFIG mag 0") == 0) {
                send_reply("OK: Magnetometer disabled\r\n"); // vedno izklopljen
            }  else if(strcmp(line, "CONFIG comp 1") == 0) {
                compression_on = 1;
                send_reply("OK: Compression enabled\r\n");
            }  else if(strcmp(line,"CONFIG comp 0") == 0) {
                compression_on = 0;
                send_reply("OK: Compression disabled\r\n");
            }
            else if(strncmp(line, "CONFIG", 6) == 0) {
                send_reply("ERROR: Usage: CONFIG <gyro|accel|mic|comp> <0|1>\r\n");
            } else if(len > 0) {
                send_reply("ERROR: Unknown command\r\n");
            }

            len = 0;
        } else if(byte == '\r') {

        } else {
            if(len < 63) {
                line[len] = byte;
                len++;
            }
        }
    }
}
/* USER CODE END 0 */

/**
 * @brief  The application entry point.
 * @retval int
 */
int main(void) {

    /* USER CODE BEGIN 1 */

    /* USER CODE END 1 */

    /* MCU
     * Configuration--------------------------------------------------------*/

    /* Reset of all peripherals, Initializes the Flash interface and the
     * Systick. */
    HAL_Init();

    /* USER CODE BEGIN Init */

    /* USER CODE END Init */

    /* Configure the system clock */
    SystemClock_Config();

    /* USER CODE BEGIN SysInit */

    /* USER CODE END SysInit */

    /* Initialize all configured peripherals */
    MX_GPIO_Init();
    MX_DMA_Init();
    MX_I2C1_Init();
    MX_I2S2_Init();
    MX_SPI1_Init();
    /* USER CODE BEGIN 2 */

    /* USER CODE END 2 */

    /* Init scheduler */
    osKernelInitialize();

    /* USER CODE BEGIN RTOS_MUTEX */
    /* add mutexes, ... */
    /* USER CODE END RTOS_MUTEX */

    /* USER CODE BEGIN RTOS_SEMAPHORES */
    /* add semaphores, ... */
    /* USER CODE END RTOS_SEMAPHORES */

    /* USER CODE BEGIN RTOS_TIMERS */
    /* start timers, add new ones, ... */
    /* USER CODE END RTOS_TIMERS */

    /* USER CODE BEGIN RTOS_QUEUES */
    /* add queues, ... */
    imu_queue = xQueueCreate(32, sizeof(imu_sample_t));
    if(imu_queue == NULL) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    mic_queue = xQueueCreate(8, sizeof(mic_block_t)); // 8 blokov = 80 ms zvoka
    if(mic_queue == NULL) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    usb_queue = xQueueCreate(3, sizeof(usb_msg_t));
    if(usb_queue == NULL) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    cmd_stream = xStreamBufferCreate(128, 1);
    if(cmd_stream == NULL) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }
    /* USER CODE END RTOS_QUEUES */

    /* Create the thread(s) */
    /* creation of defaultTask */
    defaultTaskHandle =
        osThreadNew(StartDefaultTask, NULL, &defaultTask_attributes);

    /* USER CODE BEGIN RTOS_THREADS */
    /* add threads, ... */
    BaseType_t imu_ok =
        xTaskCreate(ImuTask, "ImuTask", 256, NULL, 5, &imu_task_handle);

    if(imu_ok != pdPASS) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    if(xTaskCreate(MicTask, "MicTask", 256, NULL, 6, &mic_task_handle) !=
       pdPASS) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    BaseType_t packet_ok =
        xTaskCreate(PacketTask, "PacketTask", 256, NULL, 4, NULL);

    if(packet_ok != pdPASS) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    if(xTaskCreate(CmdTask, "CmdTask", 256, NULL, 2, NULL) != pdPASS) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    if(xTaskCreate(UsbTxTask, "UsbTxTask", 256, NULL, 3, &usb_tx_task_handle) !=
       pdPASS) {
        HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
        while(1) {
        }
    }

    /* USER CODE END RTOS_THREADS */

    /* USER CODE BEGIN RTOS_EVENTS */
    /* add events, ... */
    /* USER CODE END RTOS_EVENTS */

    /* Start scheduler */
    osKernelStart();

    /* We should never get here as control is now taken by the scheduler */

    /* Infinite loop */
    /* USER CODE BEGIN WHILE */
    while(1) {
        /* USER CODE END WHILE */

        /* USER CODE BEGIN 3 */
    }
    /* USER CODE END 3 */
}

/**
 * @brief System Clock Configuration
 * @retval None
 */
void SystemClock_Config(void) {
    RCC_OscInitTypeDef RCC_OscInitStruct = {0};
    RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

    /** Configure the main internal regulator output voltage
     */
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

    /** Initializes the RCC Oscillators according to the specified parameters
     * in the RCC_OscInitTypeDef structure.
     */
    RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    RCC_OscInitStruct.HSEState = RCC_HSE_ON;
    RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
    RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    RCC_OscInitStruct.PLL.PLLM = 4;
    RCC_OscInitStruct.PLL.PLLN = 192;
    RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
    RCC_OscInitStruct.PLL.PLLQ = 8;
    if(HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK) {
        Error_Handler();
    }

    /** Initializes the CPU, AHB and APB buses clocks
     */
    RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                                  RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

    if(HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_3) != HAL_OK) {
        Error_Handler();
    }
}

/**
 * @brief I2C1 Initialization Function
 * @param None
 * @retval None
 */
static void MX_I2C1_Init(void) {

    /* USER CODE BEGIN I2C1_Init 0 */

    /* USER CODE END I2C1_Init 0 */

    /* USER CODE BEGIN I2C1_Init 1 */

    /* USER CODE END I2C1_Init 1 */
    hi2c1.Instance = I2C1;
    hi2c1.Init.ClockSpeed = 400000;
    hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_16_9;
    hi2c1.Init.OwnAddress1 = 0;
    hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
    hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
    hi2c1.Init.OwnAddress2 = 0;
    hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
    hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
    if(HAL_I2C_Init(&hi2c1) != HAL_OK) {
        Error_Handler();
    }
    /* USER CODE BEGIN I2C1_Init 2 */

    /* USER CODE END I2C1_Init 2 */
}

/**
 * @brief I2S2 Initialization Function
 * @param None
 * @retval None
 */
static void MX_I2S2_Init(void) {

    /* USER CODE BEGIN I2S2_Init 0 */

    /* USER CODE END I2S2_Init 0 */

    /* USER CODE BEGIN I2S2_Init 1 */

    /* USER CODE END I2S2_Init 1 */
    hi2s2.Instance = SPI2;
    hi2s2.Init.Mode = I2S_MODE_MASTER_RX;
    hi2s2.Init.Standard = I2S_STANDARD_LSB;
    hi2s2.Init.DataFormat = I2S_DATAFORMAT_16B;
    hi2s2.Init.MCLKOutput = I2S_MCLKOUTPUT_DISABLE;
    hi2s2.Init.AudioFreq = I2S_AUDIOFREQ_32K;
    hi2s2.Init.CPOL = I2S_CPOL_HIGH;
    hi2s2.Init.ClockSource = I2S_CLOCK_PLL;
    hi2s2.Init.FullDuplexMode = I2S_FULLDUPLEXMODE_DISABLE;
    if(HAL_I2S_Init(&hi2s2) != HAL_OK) {
        Error_Handler();
    }
    /* USER CODE BEGIN I2S2_Init 2 */

    /* USER CODE END I2S2_Init 2 */
}

/**
 * @brief SPI1 Initialization Function
 * @param None
 * @retval None
 */
static void MX_SPI1_Init(void) {

    /* USER CODE BEGIN SPI1_Init 0 */

    /* USER CODE END SPI1_Init 0 */

    /* USER CODE BEGIN SPI1_Init 1 */

    /* USER CODE END SPI1_Init 1 */
    /* SPI1 parameter configuration*/
    hspi1.Instance = SPI1;
    hspi1.Init.Mode = SPI_MODE_MASTER;
    hspi1.Init.Direction = SPI_DIRECTION_2LINES;
    hspi1.Init.DataSize = SPI_DATASIZE_8BIT;
    hspi1.Init.CLKPolarity = SPI_POLARITY_HIGH;
    hspi1.Init.CLKPhase = SPI_PHASE_2EDGE;
    hspi1.Init.NSS = SPI_NSS_SOFT;
    hspi1.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_16;
    hspi1.Init.FirstBit = SPI_FIRSTBIT_MSB;
    hspi1.Init.TIMode = SPI_TIMODE_DISABLE;
    hspi1.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
    hspi1.Init.CRCPolynomial = 10;
    if(HAL_SPI_Init(&hspi1) != HAL_OK) {
        Error_Handler();
    }
    /* USER CODE BEGIN SPI1_Init 2 */

    /* USER CODE END SPI1_Init 2 */
}

/**
 * Enable DMA controller clock
 */
static void MX_DMA_Init(void) {

    /* DMA controller clock enable */
    __HAL_RCC_DMA1_CLK_ENABLE();

    /* DMA interrupt init */
    /* DMA1_Stream3_IRQn interrupt configuration */
    HAL_NVIC_SetPriority(DMA1_Stream3_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(DMA1_Stream3_IRQn);
}

/**
 * @brief GPIO Initialization Function
 * @param None
 * @retval None
 */
static void MX_GPIO_Init(void) {
    GPIO_InitTypeDef GPIO_InitStruct = {0};
    /* USER CODE BEGIN MX_GPIO_Init_1 */

    /* USER CODE END MX_GPIO_Init_1 */

    /* GPIO Ports Clock Enable */
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOH_CLK_ENABLE();
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();

    /*Configure GPIO pin Output Level */
    HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, GPIO_PIN_SET);

    /*Configure GPIO pin Output Level */
    HAL_GPIO_WritePin(OTG_FS_PowerSwitchOn_GPIO_Port, OTG_FS_PowerSwitchOn_Pin,
                      GPIO_PIN_SET);

    /*Configure GPIO pin Output Level */
    HAL_GPIO_WritePin(GPIOD,
                      GPIO_PIN_12 | LD3_Pin | LD5_Pin | LD6_Pin | DBG_ACC_Pin |
                          DBG_PAKET_Pin | Audio_RST_Pin,
                      GPIO_PIN_RESET);

    /*Configure GPIO pin : DATA_Ready_Pin */
    GPIO_InitStruct.Pin = DATA_Ready_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(DATA_Ready_GPIO_Port, &GPIO_InitStruct);

    /*Configure GPIO pin : CS_I2C_SPI_Pin */
    GPIO_InitStruct.Pin = CS_I2C_SPI_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
    HAL_GPIO_Init(CS_I2C_SPI_GPIO_Port, &GPIO_InitStruct);

    /*Configure GPIO pins : INT1_Pin INT2_Pin */
    GPIO_InitStruct.Pin = INT1_Pin | INT2_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_EVT_RISING;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

    /*Configure GPIO pin : OTG_FS_PowerSwitchOn_Pin */
    GPIO_InitStruct.Pin = OTG_FS_PowerSwitchOn_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(OTG_FS_PowerSwitchOn_GPIO_Port, &GPIO_InitStruct);

    /*Configure GPIO pin : PA0 */
    GPIO_InitStruct.Pin = GPIO_PIN_0;
    GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

    /*Configure GPIO pin : I2S3_WS_Pin */
    GPIO_InitStruct.Pin = I2S3_WS_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF6_SPI3;
    HAL_GPIO_Init(I2S3_WS_GPIO_Port, &GPIO_InitStruct);

    /*Configure GPIO pins : PD12 LD3_Pin LD5_Pin LD6_Pin
                             Audio_RST_Pin */
    GPIO_InitStruct.Pin =
        GPIO_PIN_12 | LD3_Pin | LD5_Pin | LD6_Pin | Audio_RST_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);

    /*Configure GPIO pins : I2S3_MCK_Pin I2S3_SCK_Pin I2S3_SD_Pin */
    GPIO_InitStruct.Pin = I2S3_MCK_Pin | I2S3_SCK_Pin | I2S3_SD_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF6_SPI3;
    HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

    /*Configure GPIO pins : DBG_ACC_Pin DBG_PAKET_Pin */
    GPIO_InitStruct.Pin = DBG_ACC_Pin | DBG_PAKET_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
    HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);

    /*Configure GPIO pin : OTG_FS_OverCurrent_Pin */
    GPIO_InitStruct.Pin = OTG_FS_OverCurrent_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(OTG_FS_OverCurrent_GPIO_Port, &GPIO_InitStruct);

    /*Configure GPIO pin : PE1 */
    GPIO_InitStruct.Pin = GPIO_PIN_1;
    GPIO_InitStruct.Mode = GPIO_MODE_IT_RISING;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

    /* EXTI interrupt init*/
    HAL_NVIC_SetPriority(EXTI1_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(EXTI1_IRQn);

    /* USER CODE BEGIN MX_GPIO_Init_2 */

    /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin) {
    if(GPIO_Pin == GPIO_PIN_1 && imu_task_handle != NULL) {
        BaseType_t woken = pdFALSE;
        vTaskNotifyGiveFromISR(imu_task_handle, &woken);
        portYIELD_FROM_ISR(woken);
    }
}

// zbudi MicTask in mu pov kera polovica pdm_buf je polna
static void mic_notify(uint8_t half) {
    if(mic_task_handle != NULL) {
        BaseType_t woken = pdFALSE;
        mic_half = half;
        vTaskNotifyGiveFromISR(mic_task_handle, &woken);
        portYIELD_FROM_ISR(woken);
    }
}

// half complete callback - na pou poln klic da notifiaya
void HAL_I2S_RxHalfCpltCallback(I2S_HandleTypeDef *hi2s) {
    if(hi2s->Instance == SPI2) {
        mic_notify(0);
    }
}

void HAL_I2S_RxCpltCallback(I2S_HandleTypeDef *hi2s) {
    if(hi2s->Instance == SPI2) {
        mic_notify(1);
    }
}
/* USER CODE END 4 */

/* USER CODE BEGIN Header_StartDefaultTask */
/**
 * @brief  Function implementing the defaultTask thread.
 * @param  argument: Not used
 * @retval None
 */
/* USER CODE END Header_StartDefaultTask */
void StartDefaultTask(void *argument) {
    /* init code for USB_DEVICE */
    MX_USB_DEVICE_Init();
    /* USER CODE BEGIN 5 */
    vTaskDelete(
        NULL); // to je tu zato da se zbrise, USB inicializira, pol pa se remova
               /* USER CODE END 5 */
}

/**
 * @brief  Period elapsed callback in non blocking mode
 * @note   This function is called  when TIM11 interrupt took place, inside
 * HAL_TIM_IRQHandler(). It makes a direct call to HAL_IncTick() to increment
 * a global variable "uwTick" used as application time base.
 * @param  htim : TIM handle
 * @retval None
 */
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) {
    /* USER CODE BEGIN Callback 0 */

    /* USER CODE END Callback 0 */
    if(htim->Instance == TIM11) {
        HAL_IncTick();
    }
    /* USER CODE BEGIN Callback 1 */

    /* USER CODE END Callback 1 */
}

/**
 * @brief  This function is executed in case of error occurrence.
 * @retval None
 */
void Error_Handler(void) {
    /* USER CODE BEGIN Error_Handler_Debug */
    /* User can add his own implementation to report the HAL error return state
     */
    __disable_irq();
    while(1) {
    }
    /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
 * @brief  Reports the name of the source file and the source line number
 *         where the assert_param error has occurred.
 * @param  file: pointer to the source file name
 * @param  line: assert_param error line source number
 * @retval None
 */
void assert_failed(uint8_t *file, uint32_t line) {
    /* USER CODE BEGIN 6 */
    /* User can add his own implementation to report the file name and line
       number, ex: printf("Wrong parameters value: file %s on line %d\r\n",
       file, line) */
    /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
