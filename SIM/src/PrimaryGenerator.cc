#include "PrimaryGenerator.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>

#include "G4Event.hh"
#include "G4Exception.hh"
#include "G4Gamma.hh"
#include "G4ParticleTable.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"

using namespace xena;

void SpectrumSampler::LoadMono(double keV) {
    fMono = keV;
    fE.clear();
    fCdf.clear();
}

void SpectrumSampler::LoadFile(const std::string& path) {
    fMono = -1.0;
    fE.clear();
    fCdf.clear();
    std::ifstream f(path);
    if (!f) {
        G4ExceptionDescription ed;
        ed << "Cannot open spectrum file: " << path;
        G4Exception("SpectrumSampler", "XENA_SPC01", FatalException, ed);
    }
    std::string line;
    while (std::getline(f, line)) {
        size_t h = line.find_first_not_of(" \t\r\n");
        if (h == std::string::npos || line[h] == '#') continue;
        double e = 0, p = 0;
        if (std::sscanf(line.c_str(), "%lf,%lf", &e, &p) != 2) {
            if (std::sscanf(line.c_str(), "%lf %lf", &e, &p) != 2) continue;
        }
        if (std::sscanf(line.c_str(), "%lf,%lf", &e, &p) != 2) {
            if (std::sscanf(line.c_str(), "%lf %lf", &e, &p) != 2) continue;
        }
        fE.push_back(e);
        fCdf.push_back(p);
    }
    if (fE.size() < 2) {
        G4ExceptionDescription ed;
        ed << "Spectrum file needs >= 2 rows (E_keV,pdf): " << path;
        G4Exception("SpectrumSampler", "XENA_SPC02", FatalException, ed);
    }
    std::vector<size_t> order(fE.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return fE[a] < fE[b]; });
    std::vector<double> e2(fE.size()), p2(fCdf.size());
    for (size_t i = 0; i < order.size(); ++i) {
        e2[i] = fE[order[i]];
        p2[i] = fCdf[order[i]];
    }
    fE = e2;
    fCdf = p2;
    double sum = 0;
    for (double v : fCdf) sum += v;
    if (sum <= 0) sum = 1;
    double acc = 0;
    for (auto& v : fCdf) {
        acc += v / sum;
        v = acc;
    }
    fCdf.back() = 1.0;
}

double SpectrumSampler::Sample() const {
    if (fMono > 0) return fMono;
    double r = G4UniformRand();
    auto it = std::lower_bound(fCdf.begin(), fCdf.end(), r);
    size_t k = (size_t)(it - fCdf.begin());
    if (k == 0) return fE.front();
    if (k >= fE.size()) return fE.back();
    double c1 = fCdf[k - 1], c2 = fCdf[k];
    double t = (c2 > c1) ? (r - c1) / (c2 - c1) : 0.0;
    return fE[k - 1] + t * (fE[k] - fE[k - 1]);
}

double SpectrumSampler::MeanEnergy() const {
    if (fMono > 0) return fMono;
    double sum = 0;
    for (double e : fE) sum += e;
    return sum / fE.size();
}

XENAPrimaryGenerator::XENAPrimaryGenerator(const Config& cfg) {
    fSOD = cfg.scan.sod_mm;
    fDetX = cfg.scan.sdd_mm - cfg.scan.sod_mm;
    fPitch = cfg.detector.pixel_pitch_mm;
    fFocal = cfg.source.focal_radius_mm;
    fNU = cfg.detector.n_u;
    fNV = cfg.detector.n_v;

    if (cfg.source.type == "mono") {
        fSpec.LoadMono(cfg.source.energy_keV);
    } else {
        fSpec.LoadFile(cfg.source.spectrum_file);
    }

    fGun.SetParticleDefinition(G4Gamma::Gamma());
}

void XENAPrimaryGenerator::GeneratePrimaries(G4Event* event) {
    double u = G4UniformRand() * fNU;
    double v = G4UniformRand() * fNV;
    double y = (u - 0.5 * fNU) * fPitch + (G4UniformRand() - 0.5) * fPitch;
    double z = (v - 0.5 * fNV) * fPitch + (G4UniformRand() - 0.5) * fPitch;

    double r = fFocal * std::sqrt(G4UniformRand());
    double phi = 2 * CLHEP::pi * G4UniformRand();
    G4ThreeVector src(-fSOD, r * std::cos(phi), r * std::sin(phi));
    G4ThreeVector target(fDetX, y, z);
    G4ThreeVector dir = (target - src).unit();

    fGun.SetParticlePosition(src * mm);
    fGun.SetParticleMomentumDirection(dir);
    fGun.SetParticleEnergy(fSpec.Sample() * keV);
    fGun.GeneratePrimaryVertex(event);
}
