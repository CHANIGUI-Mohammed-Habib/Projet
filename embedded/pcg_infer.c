/* Implémentation du moteur PCG. Référence bit-à-bit (réseau) : src/pcg/int8_engine.py. */
#include "pcg_infer.h"

#include <math.h>
#include <string.h>

/* ---------- Filtre passe-bande ---------- */

void pcg_bandpass_reset(pcg_bandpass_t *f) { memset(f, 0, sizeof(*f)); }

float pcg_bandpass_step(pcg_bandpass_t *f, float x) {
    for (int s = 0; s < PCG_N_SOS; ++s) {
        const float *c = &PCG_SOS[6 * s]; /* b0 b1 b2 a0 a1 a2 (a0 = 1) */
        float y = c[0] * x + f->z[s][0];
        f->z[s][0] = c[1] * x - c[4] * y + f->z[s][1];
        f->z[s][1] = c[2] * x - c[5] * y;
        x = y;
    }
    return x;
}

/* ---------- Log-mel ---------- */

/* FFT complexe radix-2 en place, n = PCG_NFFT. */
static void fft128(float *re, float *im) {
    const int n = PCG_NFFT;
    for (int i = 1, j = 0; i < n; ++i) { /* permutation par inversion de bits */
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < len / 2; ++k) {
                const float wr = PCG_TWIDDLE_COS[k * step], wi = -PCG_TWIDDLE_SIN[k * step];
                const int a = i + k, b = i + k + len / 2;
                const float xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}

void pcg_logmel(const float *x, float *out) {
    float re[PCG_NFFT], im[PCG_NFFT], power[PCG_N_BINS];
    for (int t = 0; t < PCG_N_FRAMES; ++t) {
        for (int i = 0; i < PCG_NFFT; ++i) {
            re[i] = i < PCG_FRAME ? x[t * PCG_HOP + i] * PCG_HANN[i] : 0.0f;
            im[i] = 0.0f;
        }
        fft128(re, im);
        for (int k = 0; k < PCG_N_BINS; ++k) power[k] = re[k] * re[k] + im[k] * im[k];
        for (int m = 0; m < PCG_N_MELS; ++m) {
            const float *fb = &PCG_MEL_FB[m * PCG_N_BINS];
            float e = 0.0f;
            for (int k = 0; k < PCG_N_BINS; ++k) e += fb[k] * power[k];
            out[m * PCG_N_FRAMES + t] = logf(e + 1e-6f);
        }
    }
}

/* ---------- Réseau int8 ---------- */

static int8_t requant(int64_t acc, int32_t m0, int shift, int zp_out) {
    int64_t y = ((acc * (int64_t)m0 + ((int64_t)1 << (shift - 1))) >> shift) + zp_out;
    if (y < zp_out) y = zp_out; /* ReLU fusionné */
    if (y > 127) y = 127;
    return (int8_t)y;
}

static void conv2d_s8(const pcg_conv_t *L, const int8_t *in, int h, int w, int8_t *out, int ho, int wo) {
    const int cin_g = L->in_c / L->groups, cout_g = L->out_c / L->groups;
    for (int o = 0; o < L->out_c; ++o) {
        const int g = o / cout_g;
        const int8_t *wo_ = &L->w[o * cin_g * L->kh * L->kw];
        for (int y = 0; y < ho; ++y) {
            for (int x = 0; x < wo; ++x) {
                int64_t acc = L->b[o];
                for (int c = 0; c < cin_g; ++c) {
                    const int8_t *plane = &in[(g * cin_g + c) * h * w];
                    for (int i = 0; i < L->kh; ++i) {
                        const int iy = y * L->sh + i - L->pad;
                        if (iy < 0 || iy >= h) continue; /* remplissage = zéro réel */
                        for (int j = 0; j < L->kw; ++j) {
                            const int ix = x * L->sw + j - L->pad;
                            if (ix < 0 || ix >= w) continue;
                            acc += (int32_t)(plane[iy * w + ix] - L->in_zp) * wo_[(c * L->kh + i) * L->kw + j];
                        }
                    }
                }
                out[(o * ho + y) * wo + x] = requant(acc, L->m0[o], L->shift[o], L->out_zp);
            }
        }
    }
}

float pcg_network(int8_t *arena) {
    int8_t *a = arena, *b; /* entrée en tête d'arène, sortie en queue, puis on alterne */
    int c = 1, h = PCG_IN_H, w = PCG_IN_W, at_head = 1;
    for (int l = 0; l < PCG_N_CONV; ++l) {
        const pcg_conv_t *L = &PCG_CONVS[l];
        const int ho = (h + 2 * L->pad - L->kh) / L->sh + 1, wo = (w + 2 * L->pad - L->kw) / L->sw + 1;
        const int out_n = L->out_c * ho * wo;
        b = at_head ? arena + PCG_ARENA_BYTES - out_n : arena;
        conv2d_s8(L, a, h, w, b, ho, wo);
        a = b; at_head = !at_head; c = L->out_c; h = ho; w = wo;
    }
    /* Moyenne globale entière (valeurs >= zp grâce au ReLU) puis couche dense. */
    const int zp = PCG_CONVS[PCG_N_CONV - 1].out_zp, hw = h * w;
    int64_t acc = PCG_FC_B;
    for (int ch = 0; ch < c; ++ch) {
        int64_t s = 0;
        for (int i = 0; i < hw; ++i) s += a[ch * hw + i] - zp;
        acc += ((s + hw / 2) / hw) * PCG_FC_W[ch];
    }
    return (float)acc * PCG_FC_SCALE;
}

float pcg_logit_from_logmel(float *logmel, int8_t *arena) {
    const int n = PCG_IN_H * PCG_IN_W;
    /* Normalisation par fenêtre (moyenne / écart-type), comme LogMel.normalise. */
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < n; ++i) sum += logmel[i];
    const float mean = (float)(sum / n);
    for (int i = 0; i < n; ++i) { const double d = logmel[i] - mean; sq += d * d; }
    const float inv = 1.0f / ((float)sqrt(sq / n) + 1e-5f);

    int8_t *a = arena;
    for (int i = 0; i < n; ++i) {
        const float z = (logmel[i] - mean) * inv;
        float q = floorf(z / PCG_IN_SCALE + 0.5f) + (float)PCG_IN_ZP;
        a[i] = (int8_t)(q < -128.f ? -128 : q > 127.f ? 127 : q);
    }
    return pcg_network(arena);
}

float pcg_window_prob(const float *x, int8_t *arena) {
    /* Le log-mel float vit dans l'arène, après la zone de l'entrée int8 : libre à ce stade. */
    float *logmel = (float *)(arena + ((PCG_IN_H * PCG_IN_W + 3) & ~3));
    pcg_logmel(x, logmel);
    return 1.0f / (1.0f + expf(-pcg_logit_from_logmel(logmel, arena)));
}
