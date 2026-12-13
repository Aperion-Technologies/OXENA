#ifndef XENA_TRACKINFO_HH
#define XENA_TRACKINFO_HH

#include "G4String.hh"
#include "G4VUserTrackInformation.hh"

class XENATrackInfo : public G4VUserTrackInformation {
public:
    XENATrackInfo() = default;
    ~XENATrackInfo() override = default;

    G4String creator = "primary";
    int n_compton = 0;
    int n_rayleigh = 0;
    int n_compton_obj = 0;
    int n_rayleigh_obj = 0;
    bool scored = false;

    int TotalScatter() const { return n_compton + n_rayleigh; }
    int ObjectScatter() const { return n_compton_obj + n_rayleigh_obj; }

    const G4String& GetType() const { static const G4String t = "XENATrackInfo"; return t; }
    void Print() const override {}
};

#endif
