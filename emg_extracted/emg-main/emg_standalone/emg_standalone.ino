/*
 * emg_standalone.ino
 * ===================
 * Standalone Arduino UNO sketch for acquiring 3 channels of EMG data.
 * Reads from A0, A1, A2 using BioAmp EXG Pills.
 * Filters the signals (Butterworth bandpass) and calculates envelopes.
 * Prints CSV formatted data to Serial at 115200 baud.
 */

#include "config.h"

// Struct to hold state for the 4 biquad IIR filters
struct EMGFilterState {
    float z1_1, z2_1;
    float z1_2, z2_2;
    float z1_3, z2_3;
    float z1_4, z2_4;
};

// Struct to hold all variables needed for a single EMG channel
struct EMGChannel {
    uint8_t pin;
    int circular_buffer[EMG_ENVELOPE_WINDOW];
    int data_index;
    long sum;
    EMGFilterState filter_state;
};

EMGChannel emg_channels[EMG_CHANNEL_COUNT];

void setup_emg_channels() {
    for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
        emg_channels[i].pin = EMG_PINS[i];
        emg_channels[i].data_index = 0;
        emg_channels[i].sum = 0;
        
        for (int j = 0; j < EMG_ENVELOPE_WINDOW; j++) {
            emg_channels[i].circular_buffer[j] = 0;
        }
        
        // Initialize filter states
        emg_channels[i].filter_state.z1_1 = 0; emg_channels[i].filter_state.z2_1 = 0;
        emg_channels[i].filter_state.z1_2 = 0; emg_channels[i].filter_state.z2_2 = 0;
        emg_channels[i].filter_state.z1_3 = 0; emg_channels[i].filter_state.z2_3 = 0;
        emg_channels[i].filter_state.z1_4 = 0; emg_channels[i].filter_state.z2_4 = 0;
    }
}

// Band-Pass Butterworth IIR digital filter
// Stateful per channel so we can process multiple signals
float apply_filter(float input, EMGFilterState* state) {
    float output = input;
    float x;

    x = output - 0.05159732*state->z1_1 - 0.36347401*state->z2_1;
    output = 0.01856301*x + 0.03712602*state->z1_1 + 0.01856301*state->z2_1;
    state->z2_1 = state->z1_1;
    state->z1_1 = x;

    x = output - (-0.53945795)*state->z1_2 - 0.39764934*state->z2_2;
    output = 1.00000000*x + (-2.00000000)*state->z1_2 + 1.00000000*state->z2_2;
    state->z2_2 = state->z1_2;
    state->z1_2 = x;

    x = output - 0.47319594*state->z1_3 - 0.70744137*state->z2_3;
    output = 1.00000000*x + 2.00000000*state->z1_3 + 1.00000000*state->z2_3;
    state->z2_3 = state->z1_3;
    state->z1_3 = x;

    x = output - (-1.00211112)*state->z1_4 - 0.74520226*state->z2_4;
    output = 1.00000000*x + (-2.00000000)*state->z1_4 + 1.00000000*state->z2_4;
    state->z2_4 = state->z1_4;
    state->z1_4 = x;

    return output;
}

// Envelope detection algorithm
int get_envelope(int abs_emg, EMGChannel* ch) {
    ch->sum -= ch->circular_buffer[ch->data_index];
    ch->sum += abs_emg;
    ch->circular_buffer[ch->data_index] = abs_emg;
    ch->data_index = (ch->data_index + 1) % EMG_ENVELOPE_WINDOW;
    return (ch->sum / EMG_ENVELOPE_WINDOW) * 2;
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    setup_emg_channels();
    // Short delay to let Serial Monitor attach
    delay(100);
}

void loop() {
    static unsigned long past = 0;
    unsigned long present = micros();
    unsigned long interval = present - past;
    past = present;

    static long timer = 0;
    timer -= interval;

    if (timer < 0) {
        timer += 1000000 / EMG_SAMPLE_RATE_HZ;

        for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
            int sensor_value = analogRead(emg_channels[i].pin);
            int signal = apply_filter(sensor_value, &emg_channels[i].filter_state);
            int envelop = get_envelope(abs(signal), &emg_channels[i]);

            // Output format: Sig1,Env1,Sig2,Env2,Sig3,Env3
            Serial.print(signal);
            Serial.print(",");
            Serial.print(envelop);
            
            if (i < EMG_CHANNEL_COUNT - 1) {
                Serial.print(",");
            }
        }
        Serial.println();
    }
}
