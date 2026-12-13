#include "scorestore.hh"
#include "xenaconfig.hh"
#include "Randomize.hh"
#include "G4Track.hh"
#include "G4Gamma.hh"
#include "G4VProcess.hh"
#include "G4LogicalVolume.hh"
#include <mutex>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>

namespace {

struct Buffers {
  std::vector<std::uint32_t> cTot;
  std::vector<std::uint32_t> cCat;
  std::vector<std::uint32_t> cIdeal;
  std::vector<G4double> eCat;
  std::uint64_t nEvents = 0;

  void Size() {
    const G4int nb  = (G4int)CFG().binEdges.size() - 1;
    const G4int nu  = CFG().detNu, nv = CFG().detNv;
    const size_t nPix = (size_t)nu * nv;
    if (cTot.size()  != (size_t)nb * nPix)              cTot.assign((size_t)nb * nPix, 0);
    if (cCat.size()  != (size_t)XENA_NCAT * nb * nPix)  cCat.assign((size_t)XENA_NCAT * nb * nPix, 0);
    if (cIdeal.size()!= (size_t)XENA_NCAT * nb * nPix)  cIdeal.assign((size_t)XENA_NCAT * nb * nPix, 0);
    if (eCat.size()  != (size_t)XENA_NCAT * nPix)       eCat.assign((size_t)XENA_NCAT * nPix, 0.0);
    nEvents = 0;
  }
  void Clear() { std::fill(cTot.begin(), cTot.end(), 0); std::fill(cCat.begin(), cCat.end(), 0);
                 std::fill(cIdeal.begin(), cIdeal.end(), 0); std::fill(eCat.begin(), eCat.end(), 0.0);
                 nEvents = 0; }
};

Buffers& TLS()  { static thread_local Buffers b; return b; }
Buffers& GLOB() { static Buffers g;        return g; }

std::mutex& StoreMutex() { static std::mutex m; return m; }

struct ViewMeta { G4int idx = 0; G4double theta = 0; G4bool flat = false; };
ViewMeta& META() { static ViewMeta m; return m; }

G4int NB() { return (G4int)CFG().binEdges.size() - 1; }

inline size_t IdxTot(G4int b, G4int u, G4int v) {
  return ((size_t)b * CFG().detNu + u) * CFG().detNv + v;
}
inline size_t IdxCat(G4int c, G4int b, G4int u, G4int v) {
  return (((size_t)c * NB() + b) * CFG().detNu + u) * CFG().detNv + v;
}
inline size_t IdxEdep(G4int c, G4int u, G4int v) {
  return ((size_t)c * CFG().detNu + u) * CFG().detNv + v;
}


G4bool HasSub(const G4String& name, const char* sub) {
  std::string s(name);
  std::transform(s.begin(), s.end(), s.begin(), ::tolower);
  return s.find(sub) != std::string::npos;
}

G4int ClassifyFromCreator(const G4Track* trk, const XenaTrackInfo* parent) {
  if (trk->GetParentID() == 0) return CAT_PRIMARY;
  const G4bool isGamma = (trk->GetParticleDefinition() == G4Gamma::Gamma());
  if (!isGamma && parent) return parent->cat;

  const G4VProcess* cp = trk->GetCreatorProcess();
  const G4String nm = cp ? cp->GetProcessName() : "";
  if (HasSub(nm, "compt") || HasSub(nm, "rayl")) return CAT_SCATTER;
  if (HasSub(nm, "brem"))                        return CAT_BREMS;
  if (HasSub(nm, "fluo") || HasSub(nm, "pixe") || HasSub(nm, "aug")) return CAT_FLUOR;
  if (HasSub(nm, "phot")) return isGamma ? CAT_FLUOR : (parent ? parent->cat : CAT_PRIMARY);
  if (HasSub(nm, "conv") || HasSub(nm, "annihil")) return CAT_OTHER;
  if (!isGamma) return parent ? parent->cat : CAT_OTHER;
  return CAT_OTHER;
}

}

XenaTrackInfo* XenaEnsureInfo(const G4Track* trk) {
  auto* info = dynamic_cast<XenaTrackInfo*>(trk->GetUserInformation());
  if (info) return info;
  info = new XenaTrackInfo(ClassifyFromCreator(trk, nullptr));
  trk->SetUserInformation(info);
  return info;
}

G4int XenaClassifySecondary(const G4Track* sec, const XenaTrackInfo* parent) {
  return ClassifyFromCreator(sec, parent);
}


void ScoreStore::SetView(G4int idx, G4double thetaDeg, G4bool flat) {
  META().idx = idx;
  META().theta = thetaDeg;
  META().flat = flat;
  CFG().curViewIdx = idx;
  CFG().curTheta = thetaDeg;
  CFG().curFlat = flat;
}

void ScoreStore::ResetGlobal() { GLOB().Size(); GLOB().Clear(); }
void ScoreStore::ResetTLS()    { TLS().Size();  TLS().Clear(); }

void ScoreStore::MergeTLS() {
  std::lock_guard<std::mutex> lock(StoreMutex());
  Buffers& t = TLS();
  Buffers& g = GLOB();
  if (t.cTot.size() == g.cTot.size()) {
    for (size_t i = 0; i < t.cTot.size(); ++i) g.cTot[i] += t.cTot[i];
    for (size_t i = 0; i < t.cCat.size(); ++i) g.cCat[i] += t.cCat[i];
    for (size_t i = 0; i < t.cIdeal.size(); ++i) g.cIdeal[i] += t.cIdeal[i];
    for (size_t i = 0; i < t.eCat.size(); ++i) g.eCat[i] += t.eCat[i];
    g.nEvents += t.nEvents;
  }
  t.Clear();
}

void ScoreStore::AddEvent()                      { TLS().nEvents++; }
void ScoreStore::AddCounts(G4int b, G4int u, G4int v)      { TLS().cTot[IdxTot(b, u, v)]++; }
void ScoreStore::AddCatCounts(G4int c, G4int b, G4int u, G4int v) { TLS().cCat[IdxCat(c, b, u, v)]++; }
void ScoreStore::AddIdeal(G4int c, G4int b, G4int u, G4int v)     { TLS().cIdeal[IdxCat(c, b, u, v)]++; }
void ScoreStore::AddEdep(G4int c, G4int u, G4int v, G4double e)   { TLS().eCat[IdxEdep(c, u, v)] += e; }

G4int ScoreStore::BinIndex(G4double EkeV) {
  const auto& edges = CFG().binEdges;
  const G4int nb = (G4int)edges.size() - 1;
  if (nb < 1 || EkeV < edges[0] || EkeV >= edges[nb]) return -1;
  for (G4int b = 0; b < nb; ++b)
    if (EkeV < edges[b + 1]) return b;
  return -1;
}

G4int ScoreStore::BinIndexBlur(G4double EkeV) {
  const G4double R = CFG().resPct / 100.0;
  const G4double Eref = CFG().resEref / keV;
  if (R <= 0) return BinIndex(EkeV);
  const G4double sig = R * std::sqrt(EkeV * Eref) / 2.355;
  G4double e = EkeV + G4RandGauss::shoot(0.0, sig);
  if (e < 0) e = EkeV;
  return BinIndex(e);
}

G4bool ScoreStore::DetectorUV(const G4ThreeVector& pos, G4int& u, G4int& v) {
  const G4int nu = CFG().detNu, nv = CFG().detNv;
  const G4double p = CFG().detPitch;
  u = (G4int)std::floor((pos.y() + 0.5 * nu * p) / p);
  v = (G4int)std::floor((pos.z() + 0.5 * nv * p) / p);
  return (u >= 0 && u < nu && v >= 0 && v < nv);
}

void ScoreStore::WriteCurrent() {
  namespace fs = std::filesystem;
  const XenaConfig& c = CFG();
  const Buffers& g = GLOB();

  try { fs::create_directories(std::string(c.outDir)); } catch (...) {}

  std::ostringstream name;
  name << c.outDir << "/";
  if (!c.prefix.empty()) name << c.prefix;
  if (META().flat) name << "flat.dat";
  else { name << "view_" << std::setw(3) << std::setfill('0') << META().idx << ".dat"; }
  std::ofstream f(name.str(), std::ios::binary);
  if (!f) { G4cerr << "XENA: cannot open output file " << name.str() << G4endl; return; }

  const G4int nb = (G4int)c.binEdges.size() - 1;
  const G4int nu = c.detNu, nv = c.detNv;

  const char magic[8] = {'X', 'E', 'N', 'A', 'D', 'A', 'T', '1'};
  f.write(magic, 8);
  const G4int i32[9] = {1, META().flat ? 1 : 0, META().idx, nb, nu, nv, XENA_NCAT,
                        c.energyBlur ? 1 : 0, c.photonCounting ? 1 : 0};
  f.write((const char*)i32, sizeof(G4int) * 9);
  const G4double d64[9] = {META().theta, c.SDD / mm, c.SOD / mm, c.detPitch / mm,
                           c.detThick / mm, c.exposure / s, c.spotSigma / mm,
                           c.resPct, c.resEref / keV};
  f.write((const char*)d64, sizeof(G4double) * 9);
  const std::uint64_t nev = g.nEvents;
  f.write((const char*)&nev, sizeof(std::uint64_t));
  for (G4double e : c.binEdges) f.write((const char*)&e, sizeof(G4double));

  f.write((const char*)g.cTot.data(),   sizeof(std::uint32_t) * g.cTot.size());
  f.write((const char*)g.cCat.data(),   sizeof(std::uint32_t) * g.cCat.size());
  f.write((const char*)g.cIdeal.data(), sizeof(std::uint32_t) * g.cIdeal.size());
  f.write((const char*)g.eCat.data(),   sizeof(G4double) * g.eCat.size());
  f.close();

  std::uint64_t tot = 0;
  for (std::uint32_t x : g.cTot) tot += x;
  G4cout << "XENA: wrote " << name.str() << "  theta=" << META().theta << " deg"
         << "  events=" << g.nEvents << "  binned counts=" << tot << G4endl;
}
