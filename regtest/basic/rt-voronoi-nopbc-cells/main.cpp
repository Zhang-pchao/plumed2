#include "plumed/wrapper/Plumed.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
// Spectator center/assigned pairs form a second, disconnected droplet.
// They change the search strategy without changing the first four centers.
std::vector<double> evaluate(int n, bool gpu) {
  PLMD::Plumed p;
  p.cmd("setRealPrecision",int(sizeof(double)));
  p.cmd("setNatoms",3*n);
  p.cmd("setTimestep",0.001);
  p.cmd("setLogFile","/dev/null");
  p.cmd("init");
  if(gpu) {
    p.cmd("readInputLine","LOAD MODULE=gpu_voronoi");
  }
  const std::string atoms=" CENTERS=1-"+std::to_string(n)+" ASSIGNED="+std::to_string(n+1)+"-"+std::to_string(3*n);
  const std::string args=atoms+" NOPBC NLIST NL_CUTOFF=2 NL_SKIN=0.3 NL_STRIDE=4 REFERENCE=1.5 BACKEND="+(gpu ? "CUDA" : "CPU");
  p.cmd("readInputLine",("a: VORONOI_COORDINATION SELECT=1-4 POWER=2 KAPPA=5"+args).c_str());
  p.cmd("readInputLine",("b: VORONOI_DISTANCE GROUP1=1,2 GROUP2=3,4 KAPPA=7"+args).c_str());
  p.cmd("readInputLine",("c: VORONOI_POSITION SELECT=1-4 AXIS=Y ORIGIN=0.1 NORMALIZE KAPPA=5"+args).c_str());
  p.cmd("readInputLine","r: RESTRAINT ARG=a,b,c AT=0.2,-0.1,0.3 KAPPA=1,2,3");
  std::vector<double> result;
  for(int step=0; step<6; ++step) {
    std::vector<double> x(9*n),f(x.size()),mass(3*n,1.0);
    for(int i=0; i<n; ++i) {
      x[3*i]=i<4 ? 0.52*i : 300.0+0.5*(i%13);
      x[3*i+1]=0.08*(i%5);
      x[3*i+2]=i<4 ? 0.03*i : 0.48*(i/13);
      for(int h=0; h<2; ++h) {
        const int j=n+2*i+h;
        x[3*j]=x[3*i]+0.21+h*0.07;
        x[3*j+1]=x[3*i+1]+0.17;
        x[3*j+2]=x[3*i+2]+0.09;
      }
    }
    // Cross the exact cutoff on consecutive steps, then trigger a skin rebuild.
    x[3*n]=2.0+(step-1)*1e-9+(step>3 ? 0.22 : 0.0);
    x[3*n+1]=x[3*n+2]=0;
    std::array<double,9> box{{400,0,0,0,400,0,0,0,400}},vir{};
    p.cmd("setStep",step);
    p.cmd("setPositions",x.data());
    p.cmd("setMasses",mass.data());
    p.cmd("setBox",box.data());
    p.cmd("setForces",f.data());
    p.cmd("setVirial",vir.data());
    p.cmd("calc");
    double energy=0;
    p.cmd("getBias",&energy);
    result.push_back(energy);
    result.insert(result.end(),f.begin(),f.begin()+12);
    result.insert(result.end(),f.begin()+3*n,f.begin()+3*n+24);
    result.insert(result.end(),vir.begin(),vir.end());
  }
  return result;
}
}
int main() {
  const bool gpu=std::getenv("PLUMED_TEST_VORONOI_CUDA")!=nullptr;
  const auto compact=evaluate(4,false);
  const auto extended=evaluate(150,gpu);
  bool ok=true;
  for(unsigned i=0; i<compact.size(); ++i) {
    ok=ok && std::abs(compact[i]-extended[i])<1e-11;
  }
  std::ofstream("output")<<(ok?"PASS":"FAIL")<<" nonperiodic Voronoi neighbor search with isolated spectator atoms\n";
  return ok ? 0 : 1;
}
