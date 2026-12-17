/*
 * Banc de test hôte du moteur PCG : lit des entrées binaires, écrit des float32.
 *
 *   host_test net    in.bin out.bin   in : N x (32 x 184) int8 quantifiés  -> N logits
 *   host_test filter in.bin out.bin   in : signal float32                  -> signal filtré
 *   host_test logmel in.bin out.bin   in : N x 3000 float32                -> N x 32 x 184 log-mel
 *   host_test prob   in.bin out.bin   in : N x 3000 float32 filtrés        -> N probabilités
 *   host_test bench  <répétitions>    temps moyen d'une fenêtre complète (front-end + réseau)
 *   host_test info                    tailles Flash / RAM du modèle
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pcg_infer.h"

static int8_t arena[PCG_ARENA_BYTES] __attribute__((aligned(4)));

static void *read_all(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc(*size > 0 ? *size : 1);
    if (fread(buf, 1, *size, f) != (size_t)*size) { perror("lecture"); exit(1); }
    fclose(f);
    return buf;
}

static void write_all(const char *path, const float *data, long n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static long model_flash_bytes(void) {
    long total = 0;
    for (int l = 0; l < PCG_N_CONV; ++l) {
        const pcg_conv_t *L = &PCG_CONVS[l];
        total += (long)L->out_c * (L->in_c / L->groups) * L->kh * L->kw + 9L * L->out_c;
    }
    return total + PCG_FC_N + 4;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage : host_test net|filter|logmel|prob|bench|info ...\n"); return 1; }
    const char *mode = argv[1];
    const int n_in = PCG_IN_H * PCG_IN_W;

    if (!strcmp(mode, "info")) {
        printf("flash_weights_bytes %ld\nflash_frontend_bytes %ld\narena_bytes %d\n", model_flash_bytes(),
               (long)(sizeof(PCG_MEL_FB) + sizeof(PCG_HANN) + sizeof(PCG_SOS) + 2 * sizeof(PCG_TWIDDLE_COS)),
               (int)PCG_ARENA_BYTES);
        return 0;
    }
    if (!strcmp(mode, "bench")) {
        const int reps = argc > 2 ? atoi(argv[2]) : 100;
        static float x[PCG_WINDOW_SAMPLES];
        for (int i = 0; i < PCG_WINDOW_SAMPLES; ++i) x[i] = (float)((i * 7919) % 2001 - 1000) / 1000.0f;
        volatile float sink = 0.0f;
        const clock_t t0 = clock();
        for (int r = 0; r < reps; ++r) sink += pcg_window_prob(x, arena);
        const double ms = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
        printf("window_ms %.4f\n", ms);
        (void)sink;
        return 0;
    }
    if (argc < 4) { fprintf(stderr, "fichiers d'entrée et de sortie requis\n"); return 1; }
    long size;
    void *in = read_all(argv[2], &size);

    if (!strcmp(mode, "net")) {
        const long n = size / n_in;
        float *out = malloc(n * sizeof(float));
        for (long k = 0; k < n; ++k) {
            memcpy(arena, (int8_t *)in + k * n_in, n_in);
            out[k] = pcg_network(arena);
        }
        write_all(argv[3], out, n);
    } else if (!strcmp(mode, "filter")) {
        const long n = size / sizeof(float);
        float *out = malloc(n * sizeof(float));
        pcg_bandpass_t f;
        pcg_bandpass_reset(&f);
        for (long i = 0; i < n; ++i) out[i] = pcg_bandpass_step(&f, ((float *)in)[i]);
        write_all(argv[3], out, n);
    } else if (!strcmp(mode, "logmel") || !strcmp(mode, "prob")) {
        const long n = size / (sizeof(float) * PCG_WINDOW_SAMPLES);
        const int per = !strcmp(mode, "logmel") ? n_in : 1;
        float *out = malloc(n * per * sizeof(float));
        for (long k = 0; k < n; ++k) {
            const float *x = (float *)in + k * PCG_WINDOW_SAMPLES;
            if (per == 1) out[k] = pcg_window_prob(x, arena);
            else pcg_logmel(x, out + k * n_in);
        }
        write_all(argv[3], out, n * per);
    } else {
        fprintf(stderr, "mode inconnu : %s\n", mode);
        return 1;
    }
    return 0;
}
