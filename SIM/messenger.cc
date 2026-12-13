#include "messenger.hh"
#include "xenaconfig.hh"
#include "construction.hh"
#include "scorestore.hh"
#include "G4UIdirectory.hh"
#include "G4UIcommand.hh"
#include "G4UIcmdWithAString.hh"
#include "G4UIcmdWithAnInteger.hh"
#include "G4UIcmdWithABool.hh"
#include "G4UIcmdWithADouble.hh"
#include "G4UIcmdWithADoubleAndUnit.hh"
#include "G4UIparameter.hh"
#include "G4RunManager.hh"
#include "G4UImanager.hh"
#include "G4UnitsTable.hh"
#include "Randomize.hh"
#include <sstream>
#include <cmath>

XenaMessenger::XenaMessenger(DetectorConstruction* det) : fDet(det) {
  fDir = new G4UIdirectory("/xena/");
  fDir->SetGuidance("XENA X-ray CT simulation control.");

  auto states = {G4State_PreInit, G4State_Idle, G4State_GeomClosed};

  auto mkStr = [&](const char* name, const char* guid) {
    auto* c = new G4UIcmdWithAString(name, this);
    c->SetGuidance(guid);
    c->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
    return c;
  };
  auto mkDblU = [&](const char* name, const char* unit, const char* guid) {
    auto* c = new G4UIcmdWithADoubleAndUnit(name, this);
    c->SetGuidance(guid);
    c->SetDefaultUnit(unit);
    c->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
    return c;
  };

  cOutDir    = mkStr("/xena/output/dir", "Output directory for view files.");
  cPrefix    = mkStr("/xena/output/prefix", "File name prefix (optional).");
  cBins      = mkStr("/xena/bins/edges", "Comma-separated energy bin edges in keV, e.g. 15,40,70,110,160 (2..8 bins recommended).");
  cSpecFile  = mkStr("/xena/spectrum/file", "Spectrum file: lines 'E_keV weight' ('#' comments).");
  cViewsAngles = mkStr("/xena/views/angles", "Comma-separated view angles in degrees.");
  cAddBox    = mkStr("/xena/phantom/addBox", "name,material,hx,hy,hz,x,y,z[,rotZdeg] (mm).");
  cAddSphere = mkStr("/xena/phantom/addSphere", "name,material,r,x,y,z (mm).");
  cAddCyl    = mkStr("/xena/phantom/addCyl", "name,material,r,halfz,x,y,z[,rotZdeg] (mm), axis along Z.");
  cAddTube   = mkStr("/xena/phantom/addTube", "name,material,rmin,rmax,halfz,x,y,z[,rotZdeg] (mm), axis along Z.");
  cGdml      = mkStr("/xena/phantom/gdml", "Import CAD from a GDML file instead of parts.");
  cWorld     = mkStr("/xena/world/material",
                     "World medium: vacuum (G4_Galactic, default) or air (G4_AIR) — enables air "
                     "attenuation/scatter. Set before /run/initialize.");
  cMat       = new G4UIcommand("/xena/detector/material", this);
  {
    cMat->SetGuidance("Detector material: NaI (custom) or any NIST name (G4_WATER, ...).");
    auto* p = new G4UIparameter('s');
    p->SetParameterName("material");
    cMat->SetParameter(p);
    cMat->AvailableForStates(G4State_PreInit, G4State_Idle);
  }

  cSDD       = mkDblU("/xena/geometry/SDD", "mm", "Source-detector distance.");
  cSOD       = mkDblU("/xena/geometry/SOD", "mm", "Source-object (rotation axis) distance.");
  cPitch     = mkDblU("/xena/detector/pitch", "mm", "Detector pixel pitch.");
  cThick     = mkDblU("/xena/detector/thickness", "mm", "Detector (scintillator) thickness.");
  cResRef    = mkDblU("/xena/detector/resolutionRef", "keV", "Reference energy for resolution (default 662 keV).");
  cMono      = mkDblU("/xena/spectrum/mono", "keV", "Monochromatic source energy.");
  cSpot      = mkDblU("/xena/source/spot", "mm", "Focal spot Gaussian sigma (geometric blur).");
  cSrcMode   = mkStr("/xena/source/mode",
                     "aimed (ideal: every photon targets the panel) or cone (realistic divergent "
                     "collimated emission; the flat field then carries the 1/r^2 falloff).");
  cConeDeg   = new G4UIcmdWithADouble("/xena/source/coneHalfDeg", this);
  cConeDeg->SetGuidance("Cone half-angle in degrees (cone mode); 0 = auto: cover the panel face.");
  cConeDeg->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
  cExposure  = mkDblU("/xena/exposure", "s", "Exposure time per view (metadata).");

  cResolution = new G4UIcmdWithADouble("/xena/detector/resolution", this);
  cResolution->SetGuidance("Energy resolution: FWHM percent at Eref (NaI-like).");
  cResolution->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);

  cPixels = new G4UIcommand("/xena/detector/pixels", this);
  {
    cPixels->SetGuidance("Detector pixel count: nu nv (u along y, v along z).");
    auto* p1 = new G4UIparameter('i'); p1->SetParameterName("nu"); cPixels->SetParameter(p1);
    auto* p2 = new G4UIparameter('i'); p2->SetParameterName("nv"); cPixels->SetParameter(p2);
    cPixels->AvailableForStates(G4State_PreInit, G4State_Idle);
  }
  cKVp = new G4UIcommand("/xena/spectrum/kVp", this);
  {
    cKVp->SetGuidance("Tube spectrum: kVp (Kramers continuum + W K lines) and lines on/off.");
    auto* p1 = new G4UIparameter('d'); p1->SetParameterName("kVp"); cKVp->SetParameter(p1);
    auto* p2 = new G4UIparameter('b'); p2->SetParameterName("lines"); cKVp->SetParameter(p2);
    cKVp->AvailableForStates(G4State_PreInit, G4State_Idle);
  }
  cViewsEven = new G4UIcommand("/xena/views/even", this);
  {
    cViewsEven->SetGuidance("Evenly spaced views: n startDeg stopDeg.");
    auto* p1 = new G4UIparameter('i'); p1->SetParameterName("n"); cViewsEven->SetParameter(p1);
    auto* p2 = new G4UIparameter('d'); p2->SetParameterName("start"); cViewsEven->SetParameter(p2);
    auto* p3 = new G4UIparameter('d'); p3->SetParameterName("stop"); cViewsEven->SetParameter(p3);
    cViewsEven->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
  }

  cNPerView  = new G4UIcmdWithAnInteger("/xena/nPrimaries", this);
  cNPerView->SetGuidance("Primary photons per view.");
  cNPerView->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
  cNFlat = new G4UIcmdWithAnInteger("/xena/nPrimariesFlat", this);
  cNFlat->SetGuidance("Primary photons for the flat field (0 = same as nPrimaries).");
  cNFlat->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
  cSeed = new G4UIcmdWithAnInteger("/xena/seed", this);
  cSeed->SetGuidance("Master random seed (set before /xena/scan/run).");
  cSeed->AvailableForStates(G4State_PreInit, G4State_Idle);

  auto mkBool = [&](const char* name, const char* guid) {
    auto* c = new G4UIcmdWithABool(name, this);
    c->SetGuidance(guid);
    c->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
    return c;
  };
  cBlur          = mkBool("/xena/detector/energyBlur", "Apply Gaussian energy blurring before binning.");
  cPhotonCounting= mkBool("/xena/scan/photonCounting", "Also score ideal incident-photon counts (no detector response).");
  cFlatField     = mkBool("/xena/scan/flatField", "Take an extra flat-field view (phantom disabled) at the end of the scan.");

  cScan = new G4UIcommand("/xena/scan/run", this);
  cScan->SetGuidance("Run the full scan: one run per view (+ flat field).");
  cScan->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);

  cPrint = new G4UIcommand("/xena/print", this);
  cPrint->SetGuidance("Print current configuration.");
  cPrint->AvailableForStates(G4State_PreInit, G4State_Idle, G4State_GeomClosed);
}

XenaMessenger::~XenaMessenger() {}

namespace {
std::vector<std::string> SplitCSV(const G4String& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    auto a = tok.find_first_not_of(" \t");
    auto b = tok.find_last_not_of(" \t");
    out.push_back((a == std::string::npos) ? "" : tok.substr(a, b - a + 1));
  }
  return out;
}
G4double SafeNum(const std::vector<std::string>& t, size_t i, G4double dflt) {
  if (i >= t.size() || t[i].empty()) return dflt;
  try { return std::stod(t[i]); } catch (...) { return dflt; }
}
G4bool ParseBool(const std::string& s) {
  return (s == "1" || s == "true" || s == "TRUE" || s == "True" || s == "on");
}
}

std::vector<G4double> XenaMessenger::ParseDoubles(const G4String& csv) const {
  std::vector<G4double> out;
  for (const auto& t : SplitCSV(csv)) {
    try { out.push_back(std::stod(t)); } catch (...) {}
  }
  return out;
}

void XenaMessenger::SetNewValue(G4UIcommand* cmd, G4String val) {
  XenaConfig& c = CFG();

  if (cmd == cOutDir)      { c.outDir = val; }
  else if (cmd == cPrefix) { c.prefix = val; }
  else if (cmd == cSDD)    { c.SDD = cSDD->GetNewDoubleValue(val); }
  else if (cmd == cSOD)    { c.SOD = cSOD->GetNewDoubleValue(val); }
  else if (cmd == cPitch)  { c.detPitch = cPitch->GetNewDoubleValue(val); }
  else if (cmd == cThick)  { c.detThick = cThick->GetNewDoubleValue(val); }
  else if (cmd == cResRef) { c.resEref = cResRef->GetNewDoubleValue(val); }
  else if (cmd == cResolution) { c.resPct = cResolution->GetNewDoubleValue(val); }
  else if (cmd == cBlur)   { c.energyBlur = cBlur->GetNewBoolValue(val); }
  else if (cmd == cPixels) {
    std::stringstream ss(val);
    G4int nu, nv;
    ss >> nu >> nv;
    if (nu > 0 && nv > 0) { c.detNu = nu; c.detNv = nv; }
  }
  else if (cmd == cMat) {
    std::stringstream ss(val);
    std::string m;
    ss >> m;
    if (!m.empty()) c.detMatName = m;
  }
  else if (cmd == cWorld) {
    std::stringstream ss(val);
    std::string m;
    ss >> m;
    if (!m.empty()) c.worldMaterial = m;
  }
  else if (cmd == cBins) {
    auto e = ParseDoubles(val);
    if (e.size() >= 3) c.binEdges = e;
    else G4cerr << "XENA: need at least 3 bin edges (2 bins)\n";
  }
  else if (cmd == cMono)     { c.spectrum.Mono(cMono->GetNewDoubleValue(val) / keV); }
  else if (cmd == cSpecFile) { if (!c.spectrum.LoadFile(val)) G4cerr << "XENA: cannot read spectrum file " << val << "\n"; }
  else if (cmd == cKVp) {
    std::vector<std::string> tok;
    std::stringstream ss(val);
    std::string w;
    while (ss >> w) tok.push_back(w);
    G4double kvp = tok.empty() ? 100. : SafeNum(tok, 0, 100.);
    G4bool lines = (tok.size() < 2) ? true : ParseBool(tok[1]);
    G4double filt = (tok.size() < 3) ? 2.5 : SafeNum(tok, 2, 2.5);
    c.spectrum.Tube(kvp, lines, filt);
  }
  else if (cmd == cSpot)     { c.spotSigma = cSpot->GetNewDoubleValue(val); }
  else if (cmd == cSrcMode)  {
    std::stringstream ss(val);
    std::string m;
    ss >> m;
    if (m == "cone" || m == "aimed") c.sourceMode = m;
    else G4cerr << "XENA: source mode must be 'aimed' or 'cone'\n";
  }
  else if (cmd == cConeDeg)  { c.sourceConeDeg = cConeDeg->GetNewDoubleValue(val); }
  else if (cmd == cExposure) { c.exposure = cExposure->GetNewDoubleValue(val); }
  else if (cmd == cNPerView) { c.nPerView = cNPerView->GetNewIntValue(val); }
  else if (cmd == cNFlat)    { c.nFlat = cNFlat->GetNewIntValue(val); }
  else if (cmd == cSeed)     { CLHEP::HepRandom::setTheSeed(cSeed->GetNewIntValue(val)); }
  else if (cmd == cViewsAngles) { c.views = ParseDoubles(val); }
  else if (cmd == cViewsEven) {
    std::stringstream ss(val);
    G4int n = 0;
    G4double a0 = 0., a1 = 360.;
    ss >> n >> a0 >> a1;
    if (n > 0) {
      c.views.clear();
      const G4bool full = (std::abs(a1 - a0) >= 359.999);
      const G4double step = (a1 - a0) / (full ? n : (n - 1));
      for (G4int i = 0; i < n; ++i) c.views.push_back(a0 + i * step);
    }
  }
  else if (cmd == cAddBox || cmd == cAddSphere || cmd == cAddCyl || cmd == cAddTube) {
    auto t = SplitCSV(val);
    if (t.size() < 2) { G4cerr << "XENA: bad phantom part spec: " << val << "\n"; return; }
    PhantomPart p;
    p.name = t[0];
    p.material = t[1];
    if (cmd == cAddBox && t.size() >= 8) {
      p.type = "box";
      p.a = SafeNum(t, 2, 0); p.b = SafeNum(t, 3, 0); p.c = SafeNum(t, 4, 0);
      p.x = SafeNum(t, 5, 0); p.y = SafeNum(t, 6, 0); p.z = SafeNum(t, 7, 0);
      p.rotZ = SafeNum(t, 8, 0);
    } else if (cmd == cAddSphere && t.size() >= 6) {
      p.type = "sphere";
      p.a = SafeNum(t, 2, 0);
      p.x = SafeNum(t, 3, 0); p.y = SafeNum(t, 4, 0); p.z = SafeNum(t, 5, 0);
    } else if (cmd == cAddCyl && t.size() >= 7) {
      p.type = "cyl";
      p.a = SafeNum(t, 2, 0); p.b = SafeNum(t, 3, 0);
      p.x = SafeNum(t, 4, 0); p.y = SafeNum(t, 5, 0); p.z = SafeNum(t, 6, 0);
      p.rotZ = SafeNum(t, 7, 0);
    } else if (cmd == cAddTube && t.size() >= 8) {
      p.type = "tube";
      p.a = SafeNum(t, 2, 0); p.b = SafeNum(t, 3, 0); p.c = SafeNum(t, 4, 0);
      p.x = SafeNum(t, 5, 0); p.y = SafeNum(t, 6, 0); p.z = SafeNum(t, 7, 0);
      p.rotZ = SafeNum(t, 8, 0);
    } else {
      G4cerr << "XENA: bad phantom part spec: " << val << "\n";
      return;
    }
    c.parts.push_back(p);
  }
  else if (cmd == cGdml) {
    std::stringstream ss(val);
    std::string p;
    ss >> p;
    if (!p.empty()) c.gdmlPath = p;
  }
  else if (cmd == cPhotonCounting) { c.photonCounting = cPhotonCounting->GetNewBoolValue(val); }
  else if (cmd == cFlatField)      { c.flatField = cFlatField->GetNewBoolValue(val); }
  else if (cmd == cScan)           { DoScan(); }
  else if (cmd == cPrint) {
    G4cout << "XENA config:\n"
           << "  SDD/SOD: " << c.SDD / mm << "/" << c.SOD / mm << " mm\n"
           << "  detector: " << c.detNu << "x" << c.detNv << " px, pitch "
           << c.detPitch / mm << " mm, " << c.detThick / mm << " mm " << c.detMatName
           << ", R=" << c.resPct << "% @ " << c.resEref / keV << " keV, blur="
           << c.energyBlur << "\n"
           << "  bins: ";
    for (G4double e : c.binEdges) G4cout << e << " ";
    G4cout << "keV\n  spectrum: " << c.spectrum.Describe() << "\n"
           << "  views: " << c.views.size() << ", primaries/view: " << c.nPerView
           << "\n  parts: " << c.parts.size() << (c.gdmlPath.empty() ? "" : " (+GDML)")
           << "\n  out: " << c.outDir << G4endl;
  }
}

void XenaMessenger::DoScan() {
  XenaConfig& c = CFG();
  G4RunManager* rm = G4RunManager::GetRunManager();
  G4UImanager* ui = G4UImanager::GetUIpointer();

  if (c.views.empty()) { G4cerr << "XENA: no views defined (/xena/views/...)\n"; return; }
  if (c.nPerView <= 0) { G4cerr << "XENA: nPrimaries must be > 0\n"; return; }
  if (!c.spectrum.Valid()) {
    G4cout << "XENA: spectrum not set, defaulting to 120 kVp tube" << G4endl;
    c.spectrum.Tube(120., true, 2.5);
  }
  G4cout << "XENA: initializing kernel..." << G4endl;
  ui->ApplyCommand("/run/initialize");

  G4cout << "XENA: === SCAN START: " << c.views.size() << " views, "
         << c.nPerView << " primaries each ===" << G4endl;

  for (size_t i = 0; i < c.views.size(); ++i) {
    const G4double theta = c.views[i];
    G4cout << "XENA: view " << i << "/" << c.views.size() << "  theta = " << theta << " deg" << G4endl;
    ScoreStore::SetView((G4int)i, theta, false);
    fDet->SetViewRotation(theta);
    rm->GeometryHasBeenModified();
    rm->BeamOn((G4int)c.nPerView);
  }

  if (c.flatField) {
    G4cout << "XENA: flat field (phantom disabled)" << G4endl;
    ScoreStore::SetView(-1, c.views[0], true);
    fDet->SetPhantomEnabled(false);
    rm->GeometryHasBeenModified();
    rm->BeamOn((G4int)(c.nFlat > 0 ? c.nFlat : c.nPerView));
    fDet->SetPhantomEnabled(true);
    rm->GeometryHasBeenModified();
  }
  G4cout << "XENA: === SCAN DONE ===" << G4endl;
}
