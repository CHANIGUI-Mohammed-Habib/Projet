/*
 * Moteur d'inférence PCG pour microcontrôleur (C99, sans allocation dynamique, sans dépendance).
 *
 * Chaîne complète sur la cible, pour une fenêtre de 3 s échantillonnée à 1 kHz :
 *   pcg_bandpass_*     filtre passe-bande 25-400 Hz causal (biquads), échantillon par échantillon
 *   pcg_logmel         trames de 64 ms / pas 16 ms, Hann, FFT 128 points, 32 bandes Mel, log
 *   pcg_window_prob    normalisation, quantification int8, DS-CNN entier, sigmoïde
 *
 * Toute la mémoire de travail est une arène unique de PCG_ARENA_BYTES octets fournie par l'appelant.
 * Les poids et tables (model_data.h) sont des constantes : ils restent en Flash.
 */
#ifndef PCG_INFER_H
#define PCG_INFER_H

#include <stdint.h>

#define PCG_FS 1000
#define PCG_WINDOW_SAMPLES 3000
#define PCG_FRAME 64
#define PCG_HOP 16
#define PCG_NFFT 128
#define PCG_N_BINS (PCG_NFFT / 2 + 1)
#define PCG_N_MELS 32
#define PCG_N_FRAMES (1 + (PCG_WINDOW_SAMPLES - PCG_FRAME) / PCG_HOP)

typedef struct {
    const int8_t *w;      /* (out_c, in_c / groups, kh, kw) */
    const int32_t *b;     /* (out_c) */
    const int32_t *m0;    /* multiplicateur de requantification, par canal */
    const int8_t *shift;  /* décalage à droite total, par canal */
    int in_c, out_c, kh, kw, sh, sw, pad, groups, in_zp, out_zp;
} pcg_conv_t;

#include "model_data.h"

/* L'arène doit contenir la plus grosse paire (entrée, sortie) int8 du réseau, et le log-mel float
 * de la fenêtre (placé dans la zone de sortie de la première couche, libre à ce moment-là). */
#define PCG_LOGMEL_BYTES (PCG_N_MELS * PCG_N_FRAMES * 4)
#define PCG_ARENA_BYTES (PCG_PEAK_RAM > PCG_LOGMEL_BYTES + PCG_IN_H * PCG_IN_W ? PCG_PEAK_RAM : PCG_LOGMEL_BYTES + PCG_IN_H * PCG_IN_W)

typedef struct {
    float z[PCG_N_SOS][2]; /* état des biquads (forme directe II transposée) */
} pcg_bandpass_t;

void pcg_bandpass_reset(pcg_bandpass_t *f);
float pcg_bandpass_step(pcg_bandpass_t *f, float x);

/* x : fenêtre de PCG_WINDOW_SAMPLES échantillons filtrés ; out : log-mel (PCG_N_MELS x PCG_N_FRAMES). */
void pcg_logmel(const float *x, float *out);

/* Réseau seul : entrée int8 (PCG_IN_H x PCG_IN_W) déjà placée en tête d'arène -> logit. */
float pcg_network(int8_t *arena);

/* Normalisation + quantification + réseau : log-mel brut (non normalisé) -> logit. `arena` : PCG_ARENA_BYTES octets alignés sur 4. */
float pcg_logit_from_logmel(float *logmel, int8_t *arena);

/* Chaîne complète : fenêtre filtrée -> probabilité « anormal ». */
float pcg_window_prob(const float *x, int8_t *arena);

#endif
