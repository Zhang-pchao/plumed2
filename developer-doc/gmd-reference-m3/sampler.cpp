// Synthetic M3 HMC/NCMC-family reference. Not a PLUMED Action.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using Vec=std::array<double,2>;
struct Config {
  int model=0,dim=1,method=1,length=32;
  double barrier=4,tilt=0,h=.025,gamma=1,eta=0,soft=.9;
  uint64_t seed=1,burn=0,cycles=0,stride=1,hash=0;
};
struct Point {
  double u=0,b=0,db=0;
  Vec force{};
};
struct State {
  Vec q{},p{};
  uint64_t cycle=0,forces=0,accepted=0,invalid=0;
  std::mt19937_64 normal_rng,decision_rng;
  std::normal_distribution<double> normal;
};
static uint64_t hashtext(const std::string& s) {
  uint64_t v=1469598103934665603ULL;
  for(unsigned char c:s) {
    v^=c;
    v*=1099511628211ULL;
  }
  return v;
}
static Config read(const std::string& path) {
  std::ifstream f(path);
  std::stringstream b;
  b<<f.rdbuf();
  std::string raw=b.str(),tag,extra;
  std::istringstream in(raw);
  Config c;
  in>>tag>>c.model>>c.dim>>c.method>>c.barrier>>c.tilt>>c.h>>c.gamma>>c.eta>>c.soft
    >>c.length>>c.seed>>c.burn>>c.cycles>>c.stride;
  if(!f || !in || (in>>extra) || tag!="GMD_M3_V1") {
    throw std::runtime_error("invalid config");
  }
  for(double x: {
        c.barrier,c.tilt,c.h,c.gamma,c.eta,c.soft
      })
    if(!std::isfinite(x)) {
      throw std::runtime_error("nonfinite config");
    }
  if(c.model<0 || c.model>3 || c.dim!=(c.model<=1?1:2) || c.method<0 || c.method>1 ||
      c.barrier<=0 || c.h<=0 || c.gamma<=0 || c.eta<0 || c.soft<0 || c.eta+c.soft>=1 ||
      c.length<1 || c.cycles<=c.burn || c.stride==0) {
    throw std::runtime_error("invalid parameter domain");
  }
  c.hash=hashtext(raw);
  return c;
}
static Vec mass(const Config& c) {
  return {1.,c.model==3?.05:1.};
}
static Point evaluate(const Vec& q,const Config& c) {
  double x=q[0],y=q[1];
  Point a;
  if(c.model==0) {
    a.u=.5*c.barrier*x*x;
    a.force= {-c.barrier*x,0};
    return a;
  }
  a.b=c.barrier*(x*x-1)*(x*x-1);
  a.db=4*c.barrier*x*(x*x-1);
  a.u=a.b+c.tilt*x;
  a.force= {-a.db-c.tilt,0};
  if(c.model==2) {
    double d=y-.8*x*x;
    a.u+=6*d*d;
    a.force[0]+=19.2*x*d;
    a.force[1]=-12*d;
  }
  if(c.model==3) {
    double d=y-x;
    a.u+=20*d*d;
    a.force[0]+=40*d;
    a.force[1]=-40*d;
  }
  return a;
}
static bool finite(const Vec& a) {
  return std::isfinite(a[0])&&std::isfinite(a[1]);
}
static double kinetic(const Vec& p,const Config& c) {
  Vec m=mass(c);
  double k=0;
  for(int i=0; i<c.dim; ++i) {
    k+=p[i]*p[i]/(2*m[i]);
  }
  return k;
}
static std::vector<double> schedule(int n,double a) {
  std::vector<double> v(n);
  // Assign reflected entries, rather than trusting transcendental roundoff symmetry.
  for(int j=0; j<(n+1)/2; ++j) {
    double z=std::sin(std::acos(-1.)*(j+.5)/n);
    v[j]=v[n-1-j]=a*z*z;
  }
  return v;
}
static void verlet(Vec& q,Vec& p,Point& a,const Config& c,double soft,uint64_t& work) {
  Vec m=mass(c);
  for(int i=0; i<c.dim; ++i) {
    double f=a.force[i]+(i==0?(c.eta+soft)*a.db:0.);
    p[i]+=.5*c.h*f;
    q[i]+=c.h*p[i]/m[i];
  }
  a=evaluate(q,c);
  ++work;
  for(int i=0; i<c.dim; ++i) {
    p[i]+=.5*c.h*(a.force[i]+(i==0?(c.eta+soft)*a.db:0.));
  }
}
static double uniform(std::mt19937_64& r) {
  return std::generate_canonical<double,53>(r);
}
static double advance(State& s,Point& a,const Config& c,
                      const std::array<std::vector<double>,2>& protocols) {
  Vec m=mass(c);
  if(c.method==0) {
    for(int i=0; i<c.dim; ++i) {
      s.p[i]+=.5*c.h*(a.force[i]+(i==0?c.eta*a.db:0.));
      s.q[i]+=.5*c.h*s.p[i]/m[i];
      double e=std::exp(-c.gamma*c.h);
      s.p[i]=e*s.p[i]+std::sqrt(m[i]*(-std::expm1(-2*c.gamma*c.h)))*s.normal(s.normal_rng);
      s.q[i]+=.5*c.h*s.p[i]/m[i];
    }
    a=evaluate(s.q,c);
    ++s.forces;
    for(int i=0; i<c.dim; ++i) {
      s.p[i]+=.5*c.h*(a.force[i]+(i==0?c.eta*a.db:0.));
    }
    if(!finite(s.q)||!finite(s.p)||!std::isfinite(a.u)) {
      throw std::runtime_error("unstable MD; no clipping");
    }
    ++s.accepted;
    ++s.cycle;
    return 0.;
  }
  for(int i=0; i<c.dim; ++i) {
    s.p[i]=std::sqrt(m[i])*s.normal(s.normal_rng);
  }
  Vec q=s.q,p=s.p;
  Point proposed=a;
  double h0=a.u-c.eta*a.b+kinetic(p,c);
  const auto& protocol=protocols[uniform(s.decision_rng)<.5?0:1];
  bool valid=true;
  for(double soft:protocol) {
    verlet(q,p,proposed,c,soft,s.forces);
    if(!finite(q)||!finite(p)||!std::isfinite(proposed.u)) {
      valid=false;
      break;
    }
  }
  double dh=valid?proposed.u-c.eta*proposed.b+kinetic(p,c)-h0:std::numeric_limits<double>::infinity();
  double u=uniform(s.decision_rng);
  if(valid && std::log(u)<-dh) {
    s.q=q;
    for(int i=0; i<c.dim; ++i) {
      s.p[i]=-p[i];
    }
    a=proposed;
    ++s.accepted;
  }
  if(!valid) {
    ++s.invalid;
  }
  ++s.cycle;
  return dh;
}
static State initial(const Config& c) {
  State s;
  s.q[0]=c.model==0?0.:(c.seed%2?1.:-1.);
  if(c.model==2) {
    s.q[1]=.8;
  }
  if(c.model==3) {
    s.q[1]=s.q[0];
  }
  s.normal_rng.seed(c.seed);
  s.decision_rng.seed(c.seed^0xd1b54a32d192ed03ULL);
  Vec m=mass(c);
  for(int i=0; i<c.dim; ++i) {
    s.p[i]=std::sqrt(m[i])*s.normal(s.normal_rng);
  }
  return s;
}
static void save(const State& s,const Config& c,const std::string& path) {
  std::string tmp=path+".tmp";
  if(std::ifstream(tmp)) {
    throw std::runtime_error("uncommitted checkpoint exists");
  }
  std::ofstream o(tmp);
  o<<std::setprecision(17)<<"GMD_M3_CHECKPOINT_V1 "<<c.hash<<' '<<s.cycle<<' '<<s.forces<<' '
   <<s.accepted<<' '<<s.invalid<<'\n';
  for(auto v: {
        s.q,s.p
      })
    for(double x:v) {
      o<<x<<' ';
    }
  o<<'\n'<<s.normal_rng<<'\n'<<s.decision_rng<<'\n'<<s.normal<<'\n';
  o.close();
  if(!o||std::rename(tmp.c_str(),path.c_str())) {
    throw std::runtime_error("checkpoint commit failed");
  }
}
static State restore(const Config& c,const std::string& path) {
  State s;
  std::ifstream in(path);
  std::string tag,extra;
  uint64_t hash=0;
  in>>tag>>hash>>s.cycle>>s.forces>>s.accepted>>s.invalid;
  for(auto p: {
        &s.q,&s.p
      })
    for(double& x:*p) {
      in>>x;
    }
  in>>s.normal_rng>>s.decision_rng>>s.normal;
  if(!in||(in>>extra)||tag!="GMD_M3_CHECKPOINT_V1"||hash!=c.hash||s.cycle>c.cycles||
      !finite(s.q)||!finite(s.p)) {
    throw std::runtime_error("checkpoint mismatch or truncation");
  }
  return s;
}
int main(int argc,char** argv) {
  try {
    if(argc>=3 && std::string(argv[1])=="--map") {
      if(argc!=9) {
        throw std::runtime_error("map CONFIG x y px py length");
      }
      Config c=read(argv[2]);
      Vec q{std::stod(argv[3]),std::stod(argv[4])};
      Vec p{std::stod(argv[5]),std::stod(argv[6])};
      int n=std::stoi(argv[7]);
      bool asymmetric=std::stoi(argv[8])!=0;
      Point a=evaluate(q,c);
      uint64_t calls=0;
      double h0=a.u-c.eta*a.b+kinetic(p,c),wp=0,ws=0,old=0;
      auto v=schedule(n,c.soft);
      if(asymmetric) {
        v[0]+=.1;
      }
      for(double t:v) {
        wp-=(t-old)*a.b;
        double before=a.u-(c.eta+t)*a.b+kinetic(p,c);
        verlet(q,p,a,c,t,calls);
        ws+=a.u-(c.eta+t)*a.b+kinetic(p,c)-before;
        old=t;
      }
      wp+=old*a.b;
      double dh=a.u-c.eta*a.b+kinetic(p,c)-h0;
      std::cout<<std::setprecision(17)<<"{\"q\":["<<q[0]<<','<<q[1]<<"],\"p\":["<<-p[0]<<','<<-p[1]
               <<"],\"delta_h\":"<<dh<<",\"protocol_work\":"<<wp<<",\"shadow_work\":"<<ws<<"}\n";
      return 0;
    }
    if(argc==6 && std::string(argv[1])=="--point") {
      Config c=read(argv[2]);
      Point a=evaluate({std::stod(argv[3]),std::stod(argv[4])},c);
      if(std::string(argv[5])!="json") {
        throw std::runtime_error("point format");
      }
      std::cout<<std::setprecision(17)<<"{\"u\":"<<a.u<<",\"b\":"<<a.b<<",\"force\":["
               <<a.force[0]<<','<<a.force[1]<<"]}\n";
      return 0;
    }
    if(argc<4 || argc>6) {
      throw std::runtime_error("usage: sampler CONFIG OUTPUT|- CHECKPOINT [RESUME|-] [STOP]");
    }
    Config c=read(argv[1]);
    bool resumed=argc>=5&&std::string(argv[4])!="-";
    State s=resumed?restore(c,argv[4]):initial(c);
    uint64_t finish=argc==6?std::stoull(argv[5]):c.cycles;
    if(finish<s.cycle||finish>c.cycles) {
      throw std::runtime_error("invalid stop cycle");
    }
    bool output=std::string(argv[2])!="-";
    std::ofstream out;
    if(output) {
      if(std::ifstream(argv[2])) {
        throw std::runtime_error("output exists");
      }
      out.open(argv[2],std::ios::binary);
    }
    Point a=evaluate(s.q,c);
    // Cache reconstruction is recorded separately and never advances the state.
    std::array<std::vector<double>,2> protocols{schedule(c.length,c.soft),schedule(c.length+1,c.soft)};
    auto began=std::clock(),prod=began;
    uint64_t first=s.cycle,initial_forces=s.forces;
    uint64_t burn_forces=s.forces,rows=0;
    for(; s.cycle<finish;) {
      if(s.cycle==c.burn) {
        prod=std::clock();
        burn_forces=s.forces;
      }
      double dh=advance(s,a,c,protocols);
      if(s.cycle>c.burn && (s.cycle-c.burn)%c.stride==0) {
        ++rows;
        if(output) {
          std::array<double,8> row{double(s.cycle),s.q[0],s.q[1],s.p[0],s.p[1],-c.eta*a.b,
                                   double(s.accepted),std::isfinite(dh)?dh:1e300};
          out.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
          if(!out) {
            throw std::runtime_error("output write failed");
          }
        }
      }
    }
    double cpu=double(std::clock()-began)/CLOCKS_PER_SEC;
    double production=double(std::clock()-prod)/CLOCKS_PER_SEC;
    if(output) {
      out.close();
    }
    save(s,c,argv[3]);
    std::cout<<std::setprecision(17)<<"{\"cycles\":"<<s.cycle-first<<",\"frames\":"<<rows
             <<",\"force_evaluations\":"<<s.forces-initial_forces<<",\"production_forces\":"<<s.forces-burn_forces
             <<",\"cpu_seconds\":"<<cpu<<",\"production_cpu_seconds\":"<<production
             <<",\"accepted_total\":"<<s.accepted<<",\"invalid_total\":"<<s.invalid
             <<",\"cache_force_evaluations\":1,\"raw_output_in_timer\":"<<(output?"true":"false")<<"}\n";
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
  }
}
