// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) 2026 Pengchao Zhang
// M2 isolated reference, derived from frozen B0 V2; no native GMD Action.
// Same-build exact checkpoints; diagonal CV Jacobians; FNV is a mismatch guard, not a cryptographic hash.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <algorithm>

using Pair = std::array<double, 2>;
using Quad = std::array<double, 4>;
struct Config {
  int model, auxiliary, gle, fused;
  double dt, gamma, gamma_y, eta, spring, mass, friction, omega, gamma_s;
  uint64_t seed, steps, burn, stride, digest;
  Pair decay{}, noise{}, sqrt_mass{};
  std::array<double, 16> E, B;
  std::array<double, 4> G, C;
};
struct Point {
  double u, bias;
  Pair force, cv, derivative;
};
struct State {
  uint64_t step=0;
  Pair q{}, p{}, z{}, r{}, thermostat{};
  std::mt19937_64 physical, auxiliary, gle;
  std::normal_distribution<double> np, na, ng;
};
static uint64_t hash_text(const std::string& text) {
  uint64_t hash=1469598103934665603ULL;
  for (unsigned char c:text) {
    hash^=c;
    hash*=1099511628211ULL;
  }
  return hash;
}
static Config read_config(const std::string& file) {
  std::ifstream f(file);
  if(!f) {
    throw std::runtime_error("missing configuration");
  }
  std::stringstream buffer;
  buffer<<f.rdbuf();
  std::string raw=buffer.str(), tag;
  std::istringstream in(raw);
  Config c{};
  in>>tag>>c.model>>c.auxiliary>>c.gle>>c.fused>>c.dt>>c.gamma>>c.gamma_y>>c.eta>>c.spring>>c.mass>>c.friction
    >>c.omega>>c.gamma_s>>c.seed>>c.steps>>c.burn>>c.stride;
  for(auto& x:c.E) {
    in>>x;
  }
  for(auto& x:c.B) {
    in>>x;
  }
  for(auto& x:c.G) {
    in>>x;
  }
  for(auto& x:c.C) {
    in>>x;
  }
  if(!in || tag!="GMD_REFERENCE_M2_V3") {
    throw std::runtime_error("invalid configuration schema");
  }
  std::string extra;
  if(in>>extra) {
    throw std::runtime_error("unexpected configuration field");
  }
  if(c.model<0 || c.model>5 || (c.auxiliary!=0 && c.auxiliary!=1) || (c.gle!=0 && c.gle!=1)
      || (c.fused!=0 && c.fused!=1) || (c.gle && c.auxiliary) || !(c.dt>0) || c.gamma<0 || c.gamma_y<0 || !(c.mass>0)
      || !(c.spring>0) || !(c.friction>0) || !c.stride || c.burn>=c.steps || c.eta<0 || c.eta>=1) {
    throw std::runtime_error("invalid physical/integration parameter");
  }
  for(auto a: {
        c.E,c.B
      })
    for(double x:a)
      if(!std::isfinite(x)) {
        throw std::runtime_error("nonfinite matrix");
      }
  for(auto a: {
        c.G,c.C
      })
    for(double x:a)
      if(!std::isfinite(x)) {
        throw std::runtime_error("nonfinite GLE matrix");
      }
  for(double x: {
        c.dt,c.gamma,c.gamma_y,c.eta,c.spring,c.mass,c.friction,c.omega,c.gamma_s
      })
    if(!std::isfinite(x)) {
      throw std::runtime_error("nonfinite parameter");
    }
  c.digest=hash_text(raw);
  for(int i=0; i<2; ++i) {
    const double g=i==0 ? c.gamma : c.gamma_y;
    c.sqrt_mass[i]=std::sqrt(i==1 && c.model==4 ? .05 : 1.);
    c.decay[i]=std::exp(-g*c.dt);
    c.noise[i]=c.sqrt_mass[i]*std::sqrt(-std::expm1(-2*g*c.dt));
  }
  if(!c.auxiliary && !c.gle && (c.gamma==0 || c.gamma_y==0)) {
    throw std::runtime_error("unthermostatted physical degree of freedom");
  }
  return c;
}
static Point evaluate(const Pair& q, const Config& c) {
  const double x=q[0], y=q[1], b=c.model==1 ? .20/(8.617333262145e-5*300.) : (c.model==3 ? 3. : 4.);
  const double quartic=b*(x*x-1)*(x*x-1), derivative=4*b*x*(x*x-1);
  Point a{};
  a.cv=q;
  a.derivative= {1.,1.};
  switch(c.model) {
  case 0:
    a.u=x*x+.6*x*y+2.5*y*y;
    a.force= {-2*x-.6*y,-.6*x-5*y};
    break;
  case 1: {
    const double ky=1./(8.617333262145e-5*300.);
    a.u=quartic+.5*ky*y*y;
    a.force= {-derivative,-ky*y};
    a.cv= {x+.25*x*x*x,0.};
    a.derivative= {1.+.75*x*x,0.};
    break;
  }
  case 2: {
    const double d=y-.8*x*x;
    a.u=quartic+6*d*d;
    a.force= {-derivative+19.2*x*d,-12*d};
    break;
  }
  case 3:
    a.u=quartic+2*(y*y-1)*(y*y-1)+1.5*x*y;
    a.force= {-derivative-1.5*y,-8*y*(y*y-1)-1.5*x};
    break;
  case 4: {
    const double d=y-x;
    a.u=quartic+20*d*d;
    a.force= {-derivative+40*d,-40*d};
    break;
  }
  case 5:
    a.u=.5*x*x+4*(y*y-1)*(y*y-1);
    a.force= {-x,-16*y*(y*y-1)};
    a.cv= {x,0.};
    a.derivative= {1.,0.};
    break;
  }
  if(c.model>=1 && c.model<=4) {
    a.bias=-c.eta*quartic;
    a.force[0]+=c.eta*derivative;
  }
  if(!std::isfinite(a.u) || !std::isfinite(a.bias)) {
    throw std::runtime_error("nonfinite PES");
  }
  return a;
}
static Pair masses(const Config& c) {
  return {1.,c.model==4 ? .05 : 1.};
}
static Pair force(const Point& a, const State& s, const Config& c) {
  Pair f=a.force;
  if(c.auxiliary)
    for(int i=0; i<2; ++i) {
      f[i]+=a.derivative[i]*c.spring*(s.z[i]-a.cv[i]);
    }
  return f;
}
static void auxiliary_update(State& s,const Point& a,const Config& c) {
  if(!c.auxiliary) {
    return;
  }
  Quad x{s.z[0]-a.cv[0],s.z[1]-a.cv[1],s.r[0],s.r[1]}, noise{}, next{};
  for(auto& v:noise) {
    v=s.na(s.auxiliary);
  }
  for(int i=0; i<4; ++i)
    for(int j=0; j<4; ++j) {
      next[i]+=c.E[4*i+j]*x[j]+c.B[4*i+j]*noise[j];
    }
  s.z= {a.cv[0]+next[0],a.cv[1]+next[1]};
  s.r= {next[2],next[3]};
}
static void atomic_ou(State& s,const Config& c) {
  if(c.gle) {
    for(int i=0; i<2; ++i) {
      const double u=s.p[i]/c.sqrt_mass[i], v=s.thermostat[i], a=s.ng(s.gle), b=s.ng(s.gle);
      s.p[i]=c.sqrt_mass[i]*(c.G[0]*u+c.G[1]*v+c.C[0]*a+c.C[1]*b);
      s.thermostat[i]=c.G[2]*u+c.G[3]*v+c.C[2]*a+c.C[3]*b;
    }
  } else {
    for(int i=0; i<2; ++i) {
      s.p[i]=c.decay[i]*s.p[i]+c.noise[i]*s.np(s.physical);
    }
  }
}
static void advance(State& s,Point& a,const Config& c) {
  const Pair mass=masses(c);
  auxiliary_update(s,a,c);
  Pair f=force(a,s,c);
  for(int i=0; i<2; ++i) {
    s.p[i]+=.5*c.dt*f[i];
    s.q[i]+=.5*c.dt*s.p[i]/mass[i];
  }
  atomic_ou(s,c);
  for(int i=0; i<2; ++i) {
    s.q[i]+=.5*c.dt*s.p[i]/mass[i];
  }
  a=evaluate(s.q,c);
  f=force(a,s,c);
  for(int i=0; i<2; ++i) {
    s.p[i]+=.5*c.dt*f[i];
  }
  if(!c.fused) {
    auxiliary_update(s,a,c);
  }
  ++s.step;
  for(auto values: {
        s.q,s.p,s.z,s.r,s.thermostat
      })
    for(double x:values)
      if(!std::isfinite(x)) {
        throw std::runtime_error("nonfinite state; no clipping performed");
      }
}
static State initial(const Config& c) {
  State s;
  s.physical.seed(c.seed);
  s.auxiliary.seed(c.seed^0x9e3779b97f4a7c15ULL);
  s.gle.seed(c.seed^0xd1b54a32d192ed03ULL);
  const double sign=(c.seed%2) ? -1. : 1.;
  s.q= {sign,0.};
  if(c.model==2) {
    s.q[1]=.8;
  }
  if(c.model==3) {
    s.q[1]=-sign;
  }
  if(c.model==4) {
    s.q[1]=sign;
  }
  if(c.model==5)
    s.q= {0.,sign};
  Pair mass=masses(c);
  Point a=evaluate(s.q,c);
  for(int i=0; i<2; ++i) {
    s.p[i]=std::sqrt(mass[i])*s.np(s.physical);
    if(c.auxiliary) {
      s.z[i]=a.cv[i]+s.na(s.auxiliary)/std::sqrt(c.spring);
      s.r[i]=std::sqrt(c.mass)*s.na(s.auxiliary);
    }
    if(c.gle) {
      s.thermostat[i]=s.ng(s.gle);
    }
  }
  return s;
}
static const char* phase(const Config& c) {
  return c.auxiliary && c.fused ? "post_atomic" : "committed";
}
static void save(const State& s,const Config& c,const std::string& path) {
  const std::string temp=path+".tmp";
  if(std::ifstream(temp)) {
    throw std::runtime_error("unfinished checkpoint exists");
  }
  std::ofstream out(temp);
  out<<std::setprecision(17)<<"GMD_CHECKPOINT_M2_V3 "<<phase(c)<<' '<<c.digest<<' '<<s.step<<'\n';
  for(auto values: {
        s.q,s.p,s.z,s.r,s.thermostat
      })
    for(double v:values) {
      out<<v<<' ';
    }
  out<<'\n'<<s.physical<<'\n'<<s.auxiliary<<'\n'<<s.gle<<'\n'<<s.np<<'\n'<<s.na<<'\n'<<s.ng<<'\n';
  out.close();
  if(!out || std::rename(temp.c_str(),path.c_str())!=0) {
    throw std::runtime_error("checkpoint commit failed");
  }
}
static State restore(const Config& c,const std::string& path) {
  State s;
  std::ifstream in(path);
  std::string tag,stored_phase,extra;
  uint64_t digest;
  in>>tag>>stored_phase>>digest>>s.step;
  if(!in || tag!="GMD_CHECKPOINT_M2_V3" || stored_phase!=phase(c) || digest!=c.digest || s.step>c.steps) {
    throw std::runtime_error("checkpoint identity/phase mismatch");
  }
  for(auto pointer: {
        &s.q,&s.p,&s.z,&s.r,&s.thermostat
      })
    for(double& v:*pointer) {
      in>>v;
    }
  in>>s.physical>>s.auxiliary>>s.gle>>s.np>>s.na>>s.ng;
  if(!in || (in>>extra)) {
    throw std::runtime_error("incomplete or trailing checkpoint payload");
  }
  for(auto values: {
        s.q,s.p,s.z,s.r,s.thermostat
      })
    for(double x:values)
      if(!std::isfinite(x)) {
        throw std::runtime_error("nonfinite checkpoint state");
      }
  return s;
}
static void observe(std::ofstream& out,const State& s,const Point& a,const Config& c) {
  const Pair mass=masses(c);
  double spring=0., kinetic=0., auxiliary_kinetic=0.;
  for(int i=0; i<2; ++i) {
    kinetic+=.5*s.p[i]*s.p[i]/mass[i];
    if(c.auxiliary) {
      spring+=.5*c.spring*std::pow(s.z[i]-a.cv[i],2);
      auxiliary_kinetic+=.5*s.r[i]*s.r[i]/c.mass;
    }
  }
  const std::array<double,18> row{double(s.step),s.q[0],s.q[1],s.p[0],s.p[1],a.cv[0],a.cv[1],s.z[0],s.z[1],s.r[0],s.r[1],s.thermostat[0],s.thermostat[1],a.u,a.bias,spring,kinetic,auxiliary_kinetic};
  out.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
  if(!out) {
    throw std::runtime_error("observation write failed");
  }
}
int main(int argc,char** argv) {
  try {
    if(argc==8 && std::string(argv[1])=="--point") {
      Config c=read_config(argv[2]);
      State s;
      s.q= {std::stod(argv[3]),std::stod(argv[4])};
      s.z= {std::stod(argv[5]),std::stod(argv[6])};
      Point a=evaluate(s.q,c);
      Pair f=force(a,s,c);
      if(std::string(argv[7])!="json") {
        throw std::runtime_error("point format must be json");
      }
      std::cout<<std::setprecision(17)<<"{\"u\":"<<a.u<<",\"bias\":"<<a.bias
               <<",\"force\":["<<f[0]<<','<<f[1]<<"],\"cv\":["<<a.cv[0]<<','<<a.cv[1]<<"]}\n";
      return 0;
    }
    if(argc<4 || argc>6) {
      throw std::runtime_error("usage: reference_md CONFIG OUTPUT CHECKPOINT [RESUME|-] [STOP_AT]");
    }
    Config c=read_config(argv[1]);
    State s=(argc>=5 && std::string(argv[4])!="-") ? restore(c,argv[4]) : initial(c);
    uint64_t finish=argc==6 ? std::stoull(argv[5]) : c.steps;
    if(finish<s.step || finish>c.steps) {
      throw std::runtime_error("invalid stop step");
    }
    if(std::ifstream(argv[2])) {
      throw std::runtime_error("output already exists");
    }
    std::ofstream out(argv[2],std::ios::binary);
    if(!out) {
      throw std::runtime_error("cannot open output");
    }
    Point a=evaluate(s.q,c);
    const auto started=std::chrono::steady_clock::now();
    const auto cpu=std::clock();
    const uint64_t initial_step=s.step;
    uint64_t observations=0;
    while(s.step<finish) {
      advance(s,a,c);
      if(s.step>c.burn && s.step%c.stride==0) {
        observe(out,s,a,c);
        ++observations;
      }
    }
    out.close();
    save(s,c,argv[3]);
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::cout<<std::setprecision(17)<<"{\"steps\":"<<s.step-initial_step<<",\"force_calls\":"<<s.step-initial_step+1
             <<",\"observations\":"<<observations<<",\"wall_seconds\":"<<seconds<<",\"cpu_seconds\":"
             <<double(std::clock()-cpu)/CLOCKS_PER_SEC<<",\"phase\":\""<<phase(c)<<"\"}\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
  }
}
