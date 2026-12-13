#include "ScoreEngine.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "Randomize.hh"
#include "CLHEP/Random/RandGauss.h"
#include "TrackInfo.hh"
#include "json.hh"

using namespace xena;

namespace {

constexpr const char* kMagic = "XENSHRD1";

void WritePod(std::ofstream& f, const void* p, size_t n) {
    f.write(reinterpret_cast<const char*>(p), (std::streamsize)n);
}

template <typename T>
void WriteVal(std::ofstream& f, const T& v) {
    WritePod(f, &v, sizeof(T));
}

}

ScoreEngine& ScoreEngine::Instance() {
    static ScoreEngine engine;
    return engine;
}

void ScoreEngine::Configure(int nSlots, const Config& cfg) {
    fNSlots = std::max(1, nSlots);
    fNU = cfg.detector.n_u;
    fNV = cfg.detector.n_v;
    fNBins = NBins(cfg);
    fPitch = cfg.detector.pixel_pitch_mm;
    fThreshold = cfg.detector.threshold_keV;
    fScope = cfg.tag_scope;
    fDumpHits = cfg.dump_hits;
    fRes = cfg.detector.res;
    fEdges = cfg.bin_edges_keV;
    fCounts.assign((size_t)fNSlots * fNV * fNU * fNBins * NTAG, 0);
    fEvents.assign(fNSlots, 0);
    fHits.clear();
    fStats.clear();
}

double ScoreEngine::Smear(double e) const {
    double rel = std::sqrt(std::pow(fRes.fwhm_frac_at_ref * std::sqrt(fRes.ref_keV / e), 2) +
                           fRes.floor_frac * fRes.floor_frac);
    double sigma = rel * e / 2.355;
    return e + CLHEP::RandGauss::shoot(0.0, sigma);
}

int ScoreEngine::BinOf(double e) const {
    for (int b = 0; b < fNBins; ++b)
        if (e >= fEdges[b] && e < fEdges[b + 1]) return b;
    return -1;
}

int ScoreEngine::TagOf(const XENATrackInfo* info) const {
    if (!info) return TAG_OTHER;
    if (info->creator == "primary") {
        int sc = (fScope == "object") ? info->ObjectScatter() : info->TotalScatter();
        return sc == 0 ? TAG_PRIMARY : TAG_SCATTER;
    }
    if (info->creator == "brems") return TAG_BREMS;
    if (info->creator == "fluo")  return TAG_FLUO;
    return TAG_OTHER;
}

bool ScoreEngine::ScoreGamma(double y, double z, double eTrue, const XENATrackInfo* info) {
    int u = (int)std::floor((y + 0.5 * fNU * fPitch) / fPitch);
    int v = (int)std::floor((z + 0.5 * fNV * fPitch) / fPitch);
    if (u < 0 || u >= fNU || v < 0 || v >= fNV) {
        fStats["out_of_panel"]++;
        return false;
    }
    double eS = Smear(eTrue);
    if (eS < fThreshold) {
        fStats["below_threshold"]++;
        return false;
    }
    int b = BinOf(eS);
    if (b < 0) {
        if (eS >= fEdges.back()) fStats["above_range"]++;
        else fStats["below_range"]++;
        return false;
    }
    int tag = TagOf(info);
    size_t idx = ((((size_t)fCurSlot * fNV + v) * fNU + (size_t)u) * fNBins + b) * NTAG + tag;
    fCounts[idx]++;
    if (fDumpHits) {
        HitRecord h;
        h.e_true = (float)eTrue;
        h.e_smeared = (float)eS;
        h.u = (uint16_t)u;
        h.v = (uint16_t)v;
        h.view = (uint16_t)fCurSlot;
        h.tag = (uint8_t)tag;
        h.flags = 0;
        fHits.push_back(h);
    }
    return true;
}

void ScoreEngine::WriteShard(const std::string& prefix, int mode,
                              const std::vector<int>& viewIds,
                              const std::vector<double>& anglesDeg,
                              const Config& cfg, const std::string& cfgJsonText) const {
    std::string binPath = prefix + ".bin";
    std::ofstream f(binPath, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write shard: " + binPath);
    WritePod(f, kMagic, 8);
    int32_t modeI = mode, nSlotsI = fNSlots, nU = fNU, nV = fNV, nB = fNBins, nT = NTAG;
    int64_t nHits = (int64_t)fHits.size();
    WriteVal(f, modeI);
    WriteVal(f, nSlotsI);
    WriteVal(f, nU);
    WriteVal(f, nV);
    WriteVal(f, nB);
    WriteVal(f, nT);
    WriteVal(f, nHits);
    for (int s = 0; s < fNSlots; ++s) {
        int32_t vid = s < (int)viewIds.size() ? viewIds[s] : -1;
        WriteVal(f, vid);
    }
    for (int s = 0; s < fNSlots; ++s) {
        int64_t ev = fEvents[s];
        WriteVal(f, ev);
    }
    if (!fCounts.empty()) WritePod(f, fCounts.data(), fCounts.size() * sizeof(int32_t));
    if (!fHits.empty()) WritePod(f, fHits.data(), fHits.size() * sizeof(HitRecord));
    f.close();

    Json meta = Json::makeObj();
    meta.set("format", Json::makeStr(
        "XENSHRD1: int32 mode,nSlots,nU,nV,nBins,nTags; int64 nHits; "
        "int32 viewIds[nSlots]; int64 nEvents[nSlots]; "
        "int32 counts[nSlots*nV*nU*nBins*nTags] (C-order [slot,v,u,bin,tag]); "
        "HitRecord hits[nHits] = {float e_true; float e_smeared; uint16 u,v,view; uint8 tag; uint8 flags}"));
    meta.set("mode", Json::makeNum(mode));
    meta.set("n_slots", Json::makeNum(fNSlots));
    meta.set("n_u", Json::makeNum(fNU));
    meta.set("n_v", Json::makeNum(fNV));
    meta.set("n_bins", Json::makeNum(fNBins));
    meta.set("n_tags", Json::makeNum((int)NTAG));
    {
        Json tags = Json::makeArr();
        for (const char* n : {"primary", "scatter", "brems", "fluo", "other"})
            tags.push(Json::makeStr(n));
        meta.set("tag_names", tags);
    }
    Json viewsArr = Json::makeArr();
    for (int s = 0; s < fNSlots; ++s) {
        Json vinfo = Json::makeObj();
        vinfo.set("view", Json::makeNum(s < (int)viewIds.size() ? viewIds[s] : -1));
        vinfo.set("angle_deg", Json::makeNum(s < (int)anglesDeg.size() ? anglesDeg[s] : 0.0));
        vinfo.set("n_events", Json::makeNum(fEvents[s]));
        viewsArr.push(vinfo);
    }
    meta.set("views", viewsArr);
    Json bins = Json::makeArr();
    for (double e : fEdges) bins.push(Json::makeNum(e));
    meta.set("bin_edges_keV", bins);
    meta.set("sod_mm", Json::makeNum(cfg.scan.sod_mm));
    meta.set("sdd_mm", Json::makeNum(cfg.scan.sdd_mm));
    Json st = Json::makeObj();
    for (const auto& kv : fStats) st.set(kv.first, Json::makeNum((double)kv.second));
    meta.set("stats", st);
    meta.set("config_json", Json::makeStr(cfgJsonText));

    std::string metaPath = prefix + ".meta.json";
    std::ofstream mf(metaPath);
    mf << meta.dump(2) << "\n";
    mf.close();
    std::printf("[xena] shard written: %s (%d slots, hits=%lld)\n",
                binPath.c_str(), fNSlots, (long long)nHits);
}
