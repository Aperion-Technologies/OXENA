#ifndef XENA_SCOREENGINE_HH
#define XENA_SCOREENGINE_HH

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "XenaConfig.hh"

struct HitRecord {
    float e_true;
    float e_smeared;
    uint16_t u;
    uint16_t v;
    uint16_t view;
    uint8_t tag;
    uint8_t flags;
};

enum { TAG_PRIMARY = 0, TAG_SCATTER = 1, TAG_BREMS = 2, TAG_FLUO = 3, TAG_OTHER = 4, NTAG = 5 };

class XENATrackInfo;

class ScoreEngine {
public:
    static ScoreEngine& Instance();

    void Configure(int nSlots, const xena::Config& cfg);
    void SetSlot(int slot) { fCurSlot = slot; }
    int CurrentSlot() const { return fCurSlot; }

    void BeginRun() {}
    void EndRun(long nEvents) { fEvents[fCurSlot] += nEvents; }

    bool ScoreGamma(double y, double z, double eTrueKeV, const XENATrackInfo* info);

    void WriteShard(const std::string& prefix, int mode,
                    const std::vector<int>& viewIds,
                    const std::vector<double>& anglesDeg,
                    const xena::Config& cfg, const std::string& cfgJsonText) const;

    long Events(int slot) const { return fEvents[slot]; }
    const std::map<std::string, long>& Stats() const { return fStats; }

private:
    ScoreEngine() = default;
    int BinOf(double eKeV) const;
    double Smear(double eKeV) const;
    int TagOf(const XENATrackInfo* info) const;

    int fNSlots = 0, fNU = 0, fNV = 0, fNBins = 0;
    int fCurSlot = 0;
    double fPitch = 1.0, fThreshold = 0.0;
    std::string fScope = "any";
    bool fDumpHits = false;
    xena::ResolutionCfg fRes;
    std::vector<double> fEdges;

    std::vector<int32_t> fCounts;
    std::vector<int64_t> fEvents;
    mutable std::vector<HitRecord> fHits;
    mutable std::map<std::string, long> fStats;
};

#endif
