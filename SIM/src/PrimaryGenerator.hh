#ifndef XENA_PRIMARYGENERATOR_HH
#define XENA_PRIMARYGENERATOR_HH

#include <string>
#include <vector>

#include "G4ParticleGun.hh"
#include "G4VUserPrimaryGeneratorAction.hh"

#include "XenaConfig.hh"

class SpectrumSampler {
public:
    void LoadMono(double keV);
    void LoadFile(const std::string& csvPath);
    double Sample() const;
    double MeanEnergy() const;
    bool IsMono() const { return fMono > 0; }

private:
    double fMono = -1.0;
    std::vector<double> fE;
    std::vector<double> fCdf;
};

class XENAPrimaryGenerator : public G4VUserPrimaryGeneratorAction {
public:
    explicit XENAPrimaryGenerator(const xena::Config& cfg);
    void GeneratePrimaries(G4Event* event) override;

private:
    G4ParticleGun fGun{1};
    SpectrumSampler fSpec;
    double fSOD = 300.0;
    double fDetX = 150.0;
    double fPitch = 1.0;
    double fFocal = 0.5;
    int fNU = 64, fNV = 64;
};

#endif
