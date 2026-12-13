#include "xena_analysis.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <float.h>


#define XENA_MAX_BINS  16
#define XENA_MAX_FRAMES 720
#define XENA_GRID_N    4
#define XENA_N_ROI     (XENA_GRID_N * XENA_GRID_N)

typedef struct {
    const char *name;
    int   Z;
    double R_thick;
    const char *description;
} XenaCalibEntry;

static const XenaCalibEntry CALIBRATION[] = {
    {"H",    1,  -0.60, "hydrogen-rich"},
    {"C",    6,  -0.59, "organic"},
    {"N",    7,  -0.58, "nitrogen compounds"},
    {"O",    8,  -0.57, "oxygen-rich"},
    {"Na",   11, -0.48, "sodium"},
    {"SiO2", 11, -0.47, "mud brick, concrete"},
    {"Al",   13, -0.44, "aluminum"},
    {"Si",   14, -0.42, "silicon, electronics"},
    {"Cl",   17, -0.40, "chlorine, PVC"},
    {"K",    19, -0.38, "potassium"},
    {"Ca",   20, -0.35, "calcium, bone, cement"},
    {"Ti",   22, -0.31, "titanium"},
    {"Cr",   24, -0.29, "chromium, stainless"},
    {"Fe",   26, -0.27, "steel"},
    {"Ni",   28, -0.25, "nickel"},
    {"Cu",   29, -0.24, "copper"},
    {"Zn",   30, -0.23, "zinc, brass"},
    {"Zr",   40, -0.18, "zirconium"},
    {"Mo",   42, -0.17, "molybdenum"},
    {"Sn",   50, -0.15, "tin"},
    {"Ba",   56, -0.14, "barium"},
    {"W",    74, -0.13, "tungsten"},
    {"Pb",   82, -0.12, "lead"},
    {"Bi",   83, -0.11, "bismuth"},
    {"Th",   90, -0.09, "thorium"},
    {"U",    92, -0.08, "uranium"},
};
#define N_CALIB (sizeof(CALIBRATION) / sizeof(CALIBRATION[0]))


typedef struct {
    uint32_t *counts;
    double theta_deg;
    int view_idx;
    uint64_t n_events;
} XenaFrameData;

struct XenaAnalyzer {
    XenaConfig cfg;
    char last_err[256];

    double *flat;
    uint64_t flat_events;
    bool has_flat;

    XenaFrameData *frames;
    int n_frames;
    int min_frames;

    double *T_maps;
    double *T_avg;
    double *R_map;
    double *att_map;
    bool *object_mask;
    bool *wall_mask;
    bool has_results;
    XenaResults results;
    char *json_buf;
};


static void set_err(XenaAnalyzer *an, const char *msg) {
    snprintf(an->last_err, sizeof(an->last_err), "%s", msg);
}

static const char* identify_material(double R, double T_mean) {
    if (isnan(R)) return "unknown";
    if (T_mean > 0.98) return "air/empty";
    if (T_mean > 0.9 && fabs(R) < 0.05) return "too_thin";
    if (fabs(R) < 0.03) return "no_spectral_contrast";

    const char *best = "unknown";
    double best_diff = 1e9;
    for (int i = 0; i < (int)N_CALIB; i++) {
        double d = fabs(R - CALIBRATION[i].R_thick);
        if (d < best_diff) {
            best_diff = d;
            best = CALIBRATION[i].name;
        }
    }
    if (best_diff > 0.12) return "mixture";
    return best;
}

static int write_png_gray(const char *path, const double *data,
                           int width, int height, double vmin, double vmax) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    unsigned char sig[] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);

    unsigned char ihdr[13] = {0};
    ihdr[0] = (width >> 24) & 0xFF;
    ihdr[1] = (width >> 16) & 0xFF;
    ihdr[2] = (width >> 8) & 0xFF;
    ihdr[3] = width & 0xFF;
    ihdr[4] = (height >> 24) & 0xFF;
    ihdr[5] = (height >> 16) & 0xFF;
    ihdr[6] = (height >> 8) & 0xFF;
    ihdr[7] = height & 0xFF;
    ihdr[8] = 8;
    ihdr[9] = 0;

    unsigned char chunk_header[8];
    chunk_header[0] = 0; chunk_header[1] = 0; chunk_header[2] = 0; chunk_header[3] = 13;
    chunk_header[4] = 'I'; chunk_header[5] = 'H'; chunk_header[6] = 'D'; chunk_header[7] = 'R';

    unsigned int crc = 0;
    for (int i = 0; i < 13; i++) crc = (crc << 1) ^ ihdr[i];

    fwrite(chunk_header, 1, 8, f);
    fwrite(ihdr, 1, 13, f);
    unsigned char crc_bytes[4] = {(crc>>24)&0xFF, (crc>>16)&0xFF, (crc>>8)&0xFF, crc&0xFF};
    fwrite(crc_bytes, 1, 4, f);

    int row_bytes = width + 1;
    int total_data = row_bytes * height;
    unsigned char *raw = malloc(total_data);
    for (int y = 0; y < height; y++) {
        raw[y * row_bytes] = 0;
        for (int x = 0; x < width; x++) {
            double v = data[y * width + x];
            double norm = (v - vmin) / (vmax - vmin);
            if (norm < 0) norm = 0;
            if (norm > 1) norm = 1;
            raw[y * row_bytes + 1 + x] = (unsigned char)(norm * 255);
        }
    }

    int n_blocks = (total_data + 65530) / 65531;
    int zlen = 2 + n_blocks * 5 + total_data;
    unsigned char *zdata = malloc(zlen + 64);
    int zi = 0;
    zdata[zi++] = 0x78;
    zdata[zi++] = 0x01;

    int remaining = total_data;
    unsigned char *ptr = raw;
    while (remaining > 0) {
        int block_size = remaining > 65530 ? 65530 : remaining;
        unsigned char is_last = (remaining <= 65530) ? 1 : 0;
        zdata[zi++] = is_last;
        zdata[zi++] = block_size & 0xFF;
        zdata[zi++] = (block_size >> 8) & 0xFF;
        zdata[zi++] = (~block_size) & 0xFF;
        zdata[zi++] = ((~block_size) >> 8) & 0xFF;
        memcpy(zdata + zi, ptr, block_size);
        zi += block_size;
        ptr += block_size;
        remaining -= block_size;
    }
    unsigned int a = 1, b = 0;
    for (int i = 0; i < total_data; i++) {
        a = (a + raw[i]) % 65521;
        b = (b + a) % 65521;
    }
    unsigned int adler = (b << 16) | a;
    zdata[zi++] = (adler >> 24) & 0xFF;
    zdata[zi++] = (adler >> 16) & 0xFF;
    zdata[zi++] = (adler >> 8) & 0xFF;
    zdata[zi++] = adler & 0xFF;

    unsigned char idat_header[8];
    idat_header[0] = (zi >> 24) & 0xFF;
    idat_header[1] = (zi >> 16) & 0xFF;
    idat_header[2] = (zi >> 8) & 0xFF;
    idat_header[3] = zi & 0xFF;
    idat_header[4] = 'I'; idat_header[5] = 'D'; idat_header[6] = 'A'; idat_header[7] = 'T';
    fwrite(idat_header, 1, 8, f);
    fwrite(zdata, 1, zi, f);

    unsigned char iend[] = {0,0,0,0, 'I','E','N','D', 0,0,0,0};
    fwrite(iend, 1, 12, f);

    free(raw);
    free(zdata);
    fclose(f);
    return 0;
}


XenaAnalyzer* xena_create(const XenaConfig *cfg) {
    if (!cfg || cfg->nu < 1 || cfg->nv < 1 || cfg->nb < 1 || cfg->nb > XENA_MAX_BINS) {
        return NULL;
    }

    XenaAnalyzer *an = calloc(1, sizeof(XenaAnalyzer));
    if (!an) return NULL;

    memcpy(&an->cfg, cfg, sizeof(XenaConfig));
    an->min_frames = 4;
    an->n_frames = 0;
    an->has_flat = false;
    an->has_results = false;
    an->json_buf = NULL;

    size_t npix = (size_t)cfg->nu * cfg->nv;
    size_t ntotal = (size_t)cfg->nb * npix;

    an->flat = calloc(ntotal, sizeof(double));
    an->T_maps = calloc((size_t)XENA_MAX_FRAMES * npix, sizeof(double));
    an->T_avg = calloc(npix, sizeof(double));
    an->R_map = calloc(npix, sizeof(double));
    an->att_map = calloc(npix, sizeof(double));
    an->object_mask = calloc(npix, sizeof(bool));
    an->wall_mask = calloc(npix, sizeof(bool));
    an->frames = calloc(XENA_MAX_FRAMES, sizeof(XenaFrameData));

    if (!an->flat || !an->T_maps || !an->T_avg || !an->R_map ||
        !an->att_map || !an->object_mask || !an->wall_mask || !an->frames) {
        xena_destroy(an);
        return NULL;
    }

    strcpy(an->last_err, "");
    return an;
}

void xena_destroy(XenaAnalyzer *an) {
    if (!an) return;
    free(an->flat);
    free(an->T_maps);
    free(an->T_avg);
    free(an->R_map);
    free(an->att_map);
    free(an->object_mask);
    free(an->wall_mask);
    if (an->frames) {
        for (int i = 0; i < an->n_frames; i++) free(an->frames[i].counts);
        free(an->frames);
    }
    if (an->json_buf) free(an->json_buf);
    free(an);
}

int xena_set_flat(XenaAnalyzer *an, const uint32_t *counts, uint64_t n_events) {
    if (!an || !counts) { set_err(an, "invalid args"); return -1; }

    size_t npix = (size_t)an->cfg.nu * an->cfg.nv;
    size_t ntotal = (size_t)an->cfg.nb * npix;
    double scale = (double)n_events / (n_events > 0 ? n_events : 1);

    for (size_t i = 0; i < ntotal; i++) {
        an->flat[i] = (double)counts[i] * scale;
    }
    an->flat_events = n_events;
    an->has_flat = true;
    return 0;
}

int xena_add_frame(XenaAnalyzer *an, const XenaFrame *frame) {
    if (!an || !frame || !frame->counts) { set_err(an, "invalid args"); return -1; }
    if (!an->has_flat) { set_err(an, "flat field not set"); return -1; }
    if (an->n_frames >= XENA_MAX_FRAMES) { set_err(an, "too many frames"); return -1; }

    size_t npix = (size_t)an->cfg.nu * an->cfg.nv;
    size_t ntotal = (size_t)an->cfg.nb * npix;

    uint32_t *c = malloc(ntotal * sizeof(uint32_t));
    if (!c) { set_err(an, "out of memory"); return -1; }
    memcpy(c, frame->counts, ntotal * sizeof(uint32_t));

    int idx = an->n_frames;
    an->frames[idx].counts = c;
    an->frames[idx].theta_deg = frame->theta_deg;
    an->frames[idx].view_idx = frame->view_idx;
    an->frames[idx].n_events = frame->n_events;
    an->n_frames++;

    return an->n_frames;
}

bool xena_ready(XenaAnalyzer *an) {
    return an && an->has_flat && an->n_frames >= an->min_frames;
}

int xena_required_frames(XenaAnalyzer *an) {
    return an ? an->min_frames : -1;
}

void xena_set_min_frames(XenaAnalyzer *an, int min_frames) {
    if (an && min_frames >= 2 && min_frames <= XENA_MAX_FRAMES) {
        an->min_frames = min_frames;
    }
}

int xena_analyze(XenaAnalyzer *an, const char *output_dir) {
    if (!an) { return -1; }
    if (!xena_ready(an)) { set_err(an, "not enough frames"); return -1; }

    int nu = an->cfg.nu, nv = an->cfg.nv, nb = an->cfg.nb;
    int bin_lo = an->cfg.bin_low, bin_hi = an->cfg.bin_high;
    size_t npix = (size_t)nu * nv;
    int V = an->n_frames;

    memset(an->T_avg, 0, npix * sizeof(double));
    for (int v = 0; v < V; v++) {
        double *Tv = an->T_maps + (size_t)v * npix;
        uint32_t *yc = an->frames[v].counts;
        double nview = (double)an->frames[v].n_events;
        double nflat = (double)an->flat_events;
        double norm = nview > 0 ? nflat / nview : 1.0;

        for (int u = 0; u < nu; u++) {
            for (int w = 0; w < nv; w++) {
                double y_tot = 0, f_tot = 0;
                for (int b = 0; b < nb; b++) {
                    y_tot += yc[(size_t)b * npix + (size_t)u * nv + w];
                    f_tot += an->flat[(size_t)b * npix + (size_t)u * nv + w];
                }
                f_tot *= norm;
                Tv[(size_t)u * nv + w] = f_tot > 0 ? y_tot / f_tot : 0;
                an->T_avg[(size_t)u * nv + w] += Tv[(size_t)u * nv + w];
            }
        }
    }
    for (size_t i = 0; i < npix; i++) an->T_avg[i] /= V;

    int n_obj = 0, n_wall = 0;
    for (size_t i = 0; i < npix; i++) {
        double T = an->T_avg[i];
        an->att_map[i] = -log(T > 1e-10 ? T : 1e-10);
        an->object_mask[i] = T < 0.95;
        an->wall_mask[i] = T < 0.7;
        if (an->object_mask[i]) n_obj++;
        if (an->wall_mask[i]) n_wall++;
    }

    for (int u = 0; u < nu; u++) {
        for (int w = 0; w < nv; w++) {
            double yl = 0, yh = 0, fl = 0, fh = 0;
            for (int v = 0; v < V; v++) {
                uint32_t *yc = an->frames[v].counts;
                double nview = (double)an->frames[v].n_events;
                double nflat = (double)an->flat_events;
                double norm = nview > 0 ? nflat / nview : 1.0;
                yl += yc[(size_t)bin_lo * npix + (size_t)u * nv + w];
                yh += yc[(size_t)bin_hi * npix + (size_t)u * nv + w];
                fl += an->flat[(size_t)bin_lo * npix + (size_t)u * nv + w] * norm;
                fh += an->flat[(size_t)bin_hi * npix + (size_t)u * nv + w] * norm;
            }
            if (yl > 0 && yh > 0 && fl > 0 && fh > 0) {
                an->R_map[(size_t)u * nv + w] = log(yl / yh) - log(fl / fh);
            } else {
                an->R_map[(size_t)u * nv + w] = NAN;
            }
        }
    }

    double yl_obj = 0, yh_obj = 0, fl_obj = 0, fh_obj = 0;
    for (int u = 0; u < nu; u++) {
        for (int w = 0; w < nv; w++) {
            if (!an->object_mask[(size_t)u * nv + w]) continue;
            for (int v = 0; v < V; v++) {
                uint32_t *yc = an->frames[v].counts;
                double nview = (double)an->frames[v].n_events;
                double nflat = (double)an->flat_events;
                double norm = nview > 0 ? nflat / nview : 1.0;
                yl_obj += yc[(size_t)bin_lo * npix + (size_t)u * nv + w];
                yh_obj += yc[(size_t)bin_hi * npix + (size_t)u * nv + w];
                fl_obj += an->flat[(size_t)bin_lo * npix + (size_t)u * nv + w] * norm;
                fh_obj += an->flat[(size_t)bin_hi * npix + (size_t)u * nv + w] * norm;
            }
        }
    }
    double R_obj = (yl_obj > 0 && yh_obj > 0 && fl_obj > 0 && fh_obj > 0)
                   ? log(yl_obj / yh_obj) - log(fl_obj / fh_obj) : NAN;
    double R_snr = (yl_obj > 0 && yh_obj > 0)
                   ? fabs(R_obj) / sqrt(1.0 / yl_obj + 1.0 / yh_obj) : 0;

    double T_center = 0, T_edge = 0;
    int n_c = 0, n_e = 0;
    for (int u = nu/2 - 10; u < nu/2 + 10 && u < nu; u++) {
        for (int w = nv/2 - 10; w < nv/2 + 10 && w < nv; w++) {
            T_center += an->T_avg[(size_t)u * nv + w]; n_c++;
        }
    }
    for (int u = 10; u < 30 && u < nu; u++) {
        for (int w = nv/2 - 10; w < nv/2 + 10 && w < nv; w++) {
            T_edge += an->T_avg[(size_t)u * nv + w]; n_e++;
        }
    }
    T_center = n_c > 0 ? T_center / n_c : 0;
    T_edge = n_e > 0 ? T_edge / n_e : 0;

    int du = nu / XENA_GRID_N, dv = nv / XENA_GRID_N;
    for (int gi = 0; gi < XENA_GRID_N; gi++) {
        for (int gj = 0; gj < XENA_GRID_N; gj++) {
            int u0 = gi * du, u1 = (gi + 1) * du;
            int v0 = gj * dv, v1 = (gj + 1) * dv;
            int roi_idx = gi * XENA_GRID_N + gj;

            double T_roi = 0;
            double yl_r = 0, yh_r = 0, fl_r = 0, fh_r = 0;
            int n_roi = 0;
            for (int u = u0; u < u1; u++) {
                for (int w = v0; w < v1; w++) {
                    T_roi += an->T_avg[(size_t)u * nv + w];
                    n_roi++;
                    for (int v = 0; v < V; v++) {
                        uint32_t *yc = an->frames[v].counts;
                        double nview = (double)an->frames[v].n_events;
                        double nflat = (double)an->flat_events;
                        double norm = nview > 0 ? nflat / nview : 1.0;
                        yl_r += yc[(size_t)bin_lo * npix + (size_t)u * nv + w];
                        yh_r += yc[(size_t)bin_hi * npix + (size_t)u * nv + w];
                        fl_r += an->flat[(size_t)bin_lo * npix + (size_t)u * nv + w] * norm;
                        fh_r += an->flat[(size_t)bin_hi * npix + (size_t)u * nv + w] * norm;
                    }
                }
            }
            T_roi = n_roi > 0 ? T_roi / n_roi : 1;

            double R_roi = NAN;
            if (yl_r > 0 && yh_r > 0 && fl_r > 0 && fh_r > 0) {
                R_roi = log(yl_r / yh_r) - log(fl_r / fh_r);
            }

            an->results.roi_R[roi_idx] = R_roi;
            an->results.roi_T[roi_idx] = T_roi;
            const char *mat = identify_material(R_roi, T_roi);
            snprintf(an->results.roi_material[roi_idx],
                     sizeof(an->results.roi_material[roi_idx]), "%s", mat);
        }
    }

    an->results.n_views_used = V;
    an->results.r_value = R_obj;
    an->results.r_snr = R_snr;
    an->results.t_center = T_center;
    an->results.t_edge = T_edge;
    an->results.object_pixels = n_obj;
    an->results.total_pixels = (int)npix;

    double T_obj_mean = 0;
    int n_t = 0;
    for (size_t i = 0; i < npix; i++) {
        if (an->object_mask[i]) { T_obj_mean += an->T_avg[i]; n_t++; }
    }
    T_obj_mean = n_t > 0 ? T_obj_mean / n_t : 1;
    const char *mat_global = identify_material(R_obj, T_obj_mean);

    if (output_dir) {
        char path[512];

        snprintf(path, sizeof(path), "%s/T_map.png", output_dir);
        write_png_gray(path, an->T_avg, nu, nv, 0.0, 1.0);
        an->results.png_t_path = strdup(path);

        snprintf(path, sizeof(path), "%s/R_map.png", output_dir);
        double *R_display = malloc(npix * sizeof(double));
        for (size_t i = 0; i < npix; i++) {
            R_display[i] = an->object_mask[i] ? an->R_map[i] : 0;
        }
        write_png_gray(path, R_display, nu, nv, -1.0, 0.5);
        free(R_display);
        an->results.png_roi_path = strdup(path);
    }

    char json[16384];
    int off = 0;
    off += snprintf(json + off, sizeof(json) - off, "{\n");
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"n_views\": %d,\n", V);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"pixels\": \"%dx%d\",\n", nu, nv);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"counts_total\": %lld,\n",
                    (long long)(yl_obj + yh_obj));
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"object_pixels\": %d,\n  \"total_pixels\": %d,\n",
                    n_obj, (int)npix);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"object_fraction\": %.3f,\n",
                    (double)n_obj / npix);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"r_value\": %.4f,\n  \"r_snr\": %.1f,\n",
                    R_obj, R_snr);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"material_global\": \"%s\",\n", mat_global);
    off += snprintf(json + off, sizeof(json) - off,
                    "  \"t_center\": %.4f,\n  \"t_edge\": %.4f,\n",
                    T_center, T_edge);

    off += snprintf(json + off, sizeof(json) - off, "  \"roi\": [\n");
    for (int i = 0; i < XENA_N_ROI; i++) {
        off += snprintf(json + off, sizeof(json) - off,
                        "    {\"grid\": \"%d,%d\", \"T\": %.3f, \"R\": %.4f, "
                        "\"material\": \"%s\"}%s\n",
                        i / XENA_GRID_N, i % XENA_GRID_N,
                        an->results.roi_T[i],
                        an->results.roi_R[i],
                        an->results.roi_material[i],
                        i < XENA_N_ROI - 1 ? "," : "");
    }
    off += snprintf(json + off, sizeof(json) - off, "  ],\n");

    off += snprintf(json + off, sizeof(json) - off, "  \"calibration\": [\n");
    for (int i = 0; i < (int)N_CALIB; i++) {
        off += snprintf(json + off, sizeof(json) - off,
                        "    {\"name\": \"%s\", \"Z\": %d, \"R\": %.2f}%s\n",
                        CALIBRATION[i].name, CALIBRATION[i].Z,
                        CALIBRATION[i].R_thick,
                        i < (int)N_CALIB - 1 ? "," : "");
    }
    off += snprintf(json + off, sizeof(json) - off, "  ]\n}\n");

    if (an->json_buf) free(an->json_buf);
    an->json_buf = strdup(json);
    an->has_results = true;

    return 0;
}

const XenaResults* xena_get_results(XenaAnalyzer *an) {
    return an && an->has_results ? &an->results : NULL;
}

const char* xena_get_json(XenaAnalyzer *an) {
    return an && an->json_buf ? an->json_buf : NULL;
}

void xena_free_json(char *json) {
    free(json);
}

void xena_reset(XenaAnalyzer *an) {
    if (!an) return;
    for (int i = 0; i < an->n_frames; i++) {
        free(an->frames[i].counts);
        an->frames[i].counts = NULL;
    }
    an->n_frames = 0;
    an->has_results = false;
    if (an->json_buf) { free(an->json_buf); an->json_buf = NULL; }
    memset(&an->results, 0, sizeof(XenaResults));
}

const char* xena_last_error(XenaAnalyzer *an) {
    return an ? an->last_err : "null analyzer";
}
