#ifndef XENA_ANALYSIS_H
#define XENA_ANALYSIS_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>


typedef struct XenaAnalyzer XenaAnalyzer;

typedef struct {
    int32_t  nu;
    int32_t  nv;
    int32_t  nb;
    double   pitch_mm;
    double   sdd_mm;
    double   sod_mm;
    double   bin_edges_kev[16];
    int32_t  bin_low;
    int32_t  bin_high;
} XenaConfig;

typedef struct {
    const uint32_t *counts;
    double  theta_deg;
    int32_t view_idx;
    uint64_t n_events;
} XenaFrame;

typedef struct {
    char    *json_report;
    char    *png_t_path;
    char    *png_roi_path;
    int32_t  n_views_used;
    double   r_value;
    double   r_snr;
    double   t_center;
    double   t_edge;
    int32_t  object_pixels;
    int32_t  total_pixels;
    double   roi_R[16];
    double   roi_T[16];
    char     roi_material[16][24];
} XenaResults;


XenaAnalyzer* xena_create(const XenaConfig *cfg);

void xena_destroy(XenaAnalyzer *an);

int xena_set_flat(XenaAnalyzer *an, const uint32_t *counts,
                  uint64_t n_events);

int xena_add_frame(XenaAnalyzer *an, const XenaFrame *frame);

bool xena_ready(XenaAnalyzer *an);

int xena_required_frames(XenaAnalyzer *an);

void xena_set_min_frames(XenaAnalyzer *an, int min_frames);

int xena_analyze(XenaAnalyzer *an, const char *output_dir);

const XenaResults* xena_get_results(XenaAnalyzer *an);

const char* xena_get_json(XenaAnalyzer *an);

void xena_free_json(char *json);

void xena_reset(XenaAnalyzer *an);

const char* xena_last_error(XenaAnalyzer *an);

#ifdef __cplusplus
}
#endif

#endif
