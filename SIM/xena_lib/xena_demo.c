#include "xena_analysis.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NU 64
#define NV 64
#define NB 4

static void make_flat(uint32_t *counts, uint64_t n_events) {
    double spectrum[NB] = {0.30, 0.45, 0.22, 0.03};
    for (int b = 0; b < NB; b++) {
        for (int u = 0; u < NU; u++) {
            for (int v = 0; v < NV; v++) {
                double expected = n_events * spectrum[b] / (NU * NV);
                counts[b * NU * NV + u * NV + v] = (uint32_t)(expected + 0.5);
            }
        }
    }
}

static void make_frame(uint32_t *counts, uint64_t n_events,
                       double theta_deg, double wall_mu) {
    make_flat(counts, n_events);

    double spectrum[NB] = {0.30, 0.45, 0.22, 0.03};
    double bin_mu[NB] = {wall_mu * 2.0, wall_mu * 1.0,
                          wall_mu * 0.8, wall_mu * 0.7};
    for (int b = 0; b < NB; b++) {
        for (int u = 20; u < 44; u++) {
            for (int v = 20; v < 44; v++) {
                double T = exp(-bin_mu[b]);
                uint32_t *c = &counts[b * NU * NV + u * NV + v];
                *c = (uint32_t)(*c * T);
            }
        }
    }
}

int main(void) {
    printf("=== XENA Analysis Library Demo ===\n\n");

    XenaConfig cfg = {0};
    cfg.nu = NU;
    cfg.nv = NV;
    cfg.nb = NB;
    cfg.pitch_mm = 50.0;
    cfg.sdd_mm = 1600000.0;
    cfg.sod_mm = 800000.0;
    cfg.bin_edges_kev[0] = 500;
    cfg.bin_edges_kev[1] = 1500;
    cfg.bin_edges_kev[2] = 3000;
    cfg.bin_edges_kev[3] = 5000;
    cfg.bin_edges_kev[4] = 9000;
    cfg.bin_low = 1;
    cfg.bin_high = 3;

    XenaAnalyzer *an = xena_create(&cfg);
    if (!an) {
        printf("ERROR: failed to create analyzer\n");
        return 1;
    }
    printf("Analyzer created: %dx%d px, %d bins\n", cfg.nu, cfg.nv, cfg.nb);

    uint32_t *flat_counts = malloc(NB * NU * NV * sizeof(uint32_t));
    make_flat(flat_counts, 1000000);
    xena_set_flat(an, flat_counts, 1000000);
    printf("Flat field set\n");

    uint64_t n_events_per_view = 500000;
    for (int view = 0; view < 6; view++) {
        uint32_t *frame_counts = malloc(NB * NU * NV * sizeof(uint32_t));
        double theta = view * 60.0;

        make_frame(frame_counts, n_events_per_view, theta, 0.1);

        XenaFrame frame = {
            .counts = frame_counts,
            .theta_deg = theta,
            .view_idx = view,
            .n_events = n_events_per_view
        };

        int n = xena_add_frame(an, &frame);
        printf("  frame %d (θ=%.0f°) added — %d/%d collected\n",
               view, theta, n, xena_required_frames(an));
        free(frame_counts);

        if (xena_ready(an)) {
            printf("  → enough frames, ready for analysis\n");
            break;
        }
    }

    printf("\nRunning analysis...\n");
    int rc = xena_analyze(an, "/tmp/xena_demo_out");
    if (rc != 0) {
        printf("ERROR: analysis failed: %s\n", xena_last_error(an));
        xena_destroy(an);
        return 1;
    }

    const XenaResults *res = xena_get_results(an);
    if (res) {
        printf("\n=== RESULTS ===\n");
        printf("  views used:    %d\n", res->n_views_used);
        printf("  R-value:       %.4f (SNR=%.1f)\n", res->r_value, res->r_snr);
        printf("  T center:      %.4f\n", res->t_center);
        printf("  T edge:        %.4f\n", res->t_edge);
        printf("  object pixels: %d / %d\n", res->object_pixels, res->total_pixels);

        printf("\n  Per-ROI (4x4):\n");
        for (int i = 0; i < 16; i++) {
            if (res->roi_T[i] < 0.98) {
                printf("    (%d,%d): T=%.3f  R=%.4f  → %s\n",
                       i / 4, i % 4, res->roi_T[i], res->roi_R[i],
                       res->roi_material[i]);
            }
        }
    }

    const char *json = xena_get_json(an);
    if (json) {
        printf("\n=== JSON REPORT ===\n%s\n", json);
    }

    printf("PNG outputs:\n");
    printf("  /tmp/xena_demo_out/T_map.png\n");
    printf("  /tmp/xena_demo_out/R_map.png\n");

    xena_reset(an);
    printf("\nAnalyzer reset — ready for next scan\n");

    free(flat_counts);
    xena_destroy(an);
    printf("Done.\n");
    return 0;
}
