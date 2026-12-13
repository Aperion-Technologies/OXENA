#ifndef SCORESTORE_HH
#define SCORESTORE_HH

#include "globals.hh"
#include "G4VUserTrackInformation.hh"
#include "G4ThreeVector.hh"
#include <vector>

class G4Track;

class XenaTrackInfo : public G4VUserTrackInformation {
public:
  XenaTrackInfo(G4int c) : cat(c) {}
  G4int  cat{0};
  G4bool idealCounted{false};
  void Print() const override {}
};

class ScoreStore {
public:
  static void SetView(G4int idx, G4double thetaDeg, G4bool flat);

  static void ResetGlobal();
  static void ResetTLS();
  static void MergeTLS();
  static void WriteCurrent();

  static void AddEvent();
  static void AddCounts(G4int b, G4int u, G4int v);
  static void AddCatCounts(G4int cat, G4int b, G4int u, G4int v);
  static void AddIdeal(G4int cat, G4int b, G4int u, G4int v);
  static void AddEdep(G4int cat, G4int u, G4int v, G4double e);

  static G4int BinIndex(G4double EkeV);
  static G4int BinIndexBlur(G4double EkeV);

  static G4bool DetectorUV(const G4ThreeVector& pos, G4int& u, G4int& v);
};

XenaTrackInfo* XenaEnsureInfo(const G4Track* trk);
G4int XenaClassifySecondary(const G4Track* sec, const XenaTrackInfo* parent);

#endif
