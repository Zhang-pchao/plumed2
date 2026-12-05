#include "plumed/wrapper/Plumed.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
  PLMD::Plumed p;
  int atoms=2;
  double dt=0.00025;
  p.cmd("setNatoms",atoms);
  p.cmd("setTimestep",dt);
  p.cmd("setLogFile","test.log");
  p.cmd("init");
  p.cmd("readInputLine","d: DISTANCE ATOMS=1,2 NOPBC");
  p.cmd("readInputLine","s: CUSTOM ARG=d FUNC=x-2 PERIODIC=NO");
  p.cmd("readInputLine","t: CUSTOM ARG=s FUNC=asinh(x/0.10) PERIODIC=NO");
  p.cmd("readInputLine","b: RESTRAINT ARG=t AT=0 KAPPA=1");
  double value=0;
  long rank=-1;
  p.cmd("getDataRank t",&rank);
  p.cmd("setMemoryForData t",&value);
  const std::vector<double> signedValues{-1.5,-0.4,-0.1,-1e-8,0,1e-8,0.1,0.4,1.5};
  double maxValue=0,maxForce=0,maxWork=0;
  int step=0;
  for(const double s:signedValues) {
    double x[6]={0,0,0,2+s,0,0};
    double forces[6]={}, masses[2]={1,1}, box[9]={10,0,0,0,10,0,0,0,10},virial[9]={};
    p.cmd("setStep",step++);
    p.cmd("setPositions",x,{2,3});
    p.cmd("setForces",forces,{2,3});
    p.cmd("setMasses",masses,{2});
    p.cmd("setBox",box,{3,3});
    p.cmd("setVirial",virial,{3,3});
    p.cmd("calc");
    double bias=0;
    p.cmd("getBias",&bias);
    const double expected=std::asinh(s/0.1);
    const double force=-expected/std::sqrt(0.01+s*s);
    const bool finite=std::isfinite(value)&&std::isfinite(bias)
                      &&std::isfinite(forces[0])&&std::isfinite(forces[3]);
    if(!finite) {
      std::ofstream("output")<<"FAIL non-finite signed transform"<<std::endl;
      return 1;
    }
    maxValue=std::max(maxValue,std::fabs(value-expected));
    maxForce=std::max(maxForce,std::fabs(forces[3]-force));
    maxForce=std::max(maxForce,std::fabs(forces[0]+force));
    maxWork=std::max(maxWork,std::fabs(bias-0.5*expected*expected));
  }
  const bool pass=maxValue<1e-11&&maxForce<1e-10&&maxWork<1e-10;
  std::ofstream("output")<<(pass?"PASS":"FAIL")<<std::endl;
  if(!pass) {
    std::cerr<<maxValue<<" "<<maxForce<<" "<<maxWork<<std::endl;
  }
  return pass?0:1;
}
