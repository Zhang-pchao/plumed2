// Direct-current GMALA and matched synthetic baselines. Not a PLUMED Action.
#include <algorithm>
#include <array>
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
using Vec=std::array<double,2>;
struct Config {
  int model=1,method=1,gate=0,length=1;
  double eta=0,h=.002,alpha=1,mobility=0,metric=1,gamma=1;
  uint64_t seed=1,burn=0,cycles=1000,stride=1,hash=0;
};
struct Point {
  double u=0;
  Vec grad{};
  std::array<double,3> H{};
};
struct State {
  Vec q{},p{};
  int sign=1,previous_region=-1;
  std::array<double,13> sums{};
  uint64_t step=0,forces=0,accepted=0,invalid=0,zero_log_acceptance=0;
  std::mt19937_64 noise,decisions;
  std::normal_distribution<double> normal;
};
static bool finite(Vec v) {
  return std::isfinite(v[0])&&std::isfinite(v[1]);
}
static bool valid(Point a) {
  return std::isfinite(a.u)&&finite(a.grad);
}
static uint64_t hashtext(const std::string& s) {
  uint64_t a=1469598103934665603ULL;
  for(unsigned char c:s) {
    a^=c;
    a*=1099511628211ULL;
  }
  return a;
}
static Config read(const std::string& path) {
  std::ifstream f(path);
  std::stringstream b;
  b<<f.rdbuf();
  std::string raw=b.str(),tag,extra;
  Config c;
  std::istringstream s(raw);
  s>>tag>>c.model>>c.method>>c.eta>>c.h>>c.alpha>>c.gate>>c.mobility>>c.metric>>c.gamma>>c.length
   >>c.seed>>c.burn>>c.cycles>>c.stride;
  if(!f||!s||(s>>extra)||tag!="GMD_M4_V1") {
    throw std::runtime_error("invalid configuration");
  }
  for(double v: {
        c.eta,c.h,c.alpha,c.mobility,c.metric,c.gamma
      })
    if(!std::isfinite(v)) {
      throw std::runtime_error("nonfinite parameter");
    }
  if(c.model<0||c.model>1||c.method<0||c.method>6||c.eta<0||c.eta>=1||c.h<=0||
      c.alpha<0||c.gate<0||c.gate>1||c.mobility<0||c.metric<=0||c.gamma<=0||
      c.length<1||c.cycles<=c.burn||c.stride<1) {
    throw std::runtime_error("parameter domain");
  }
  c.hash=hashtext(raw);
  return c;
}
static Point evaluate(Vec q,const Config& c) {
  if(c.model==0)
    return {.5*(q[0]*q[0]+q[1]*q[1]),q,{1,0,1}};
  const double A[4]= {-200,-100,-170,15},aa[4]= {-1,-1,-6.5,.7},bb[4]= {0,0,11,.6};
  const double cc[4]= {-10,-10,-6.5,.7},xx[4]= {1,0,-.5,-1},yy[4]= {0,.5,1.5,1};
  Point a;
  a.u=146.7;
  for(int i=0; i<4; ++i) {
    double x=q[0]-xx[i],y=q[1]-yy[i];
    double z=A[i]*std::exp(aa[i]*x*x+bb[i]*x*y+cc[i]*y*y);
    a.u+=z;
    a.grad[0]+=z*(2*aa[i]*x+bb[i]*y);
    a.grad[1]+=z*(bb[i]*x+2*cc[i]*y);
    if(c.method>=5) {
      double gx=2*aa[i]*x+bb[i]*y,gy=bb[i]*x+2*cc[i]*y;
      a.H[0]+=z*(gx*gx+2*aa[i]);
      a.H[1]+=z*(gx*gy+bb[i]);
      a.H[2]+=z*(gy*gy+2*cc[i]);
    }
  }
  a.u/=20;
  for(double& v:a.H) {
    v/=20;
  }
  for(double& v:a.grad) {
    v/=20;
  }
  return a;
}
static double gate(Point a) {
  double z=(a.u-5)/2;
  return std::exp(-.5*z*z);
}
static double diffusivity(Point a,const Config& c) {
  return c.method==2?1+c.mobility*gate(a):1.;
}
static Vec drift(Point a,int sign,const Config& c) {
  double scale=1-c.eta,d=diffusivity(a,c),factor=-d;
  if(c.method==2) {
    factor+=c.mobility*gate(a)*(5-a.u)/(4*scale);
  }
  Vec b{factor*c.metric*scale*a.grad[0],factor/c.metric*scale*a.grad[1]};
  if(c.method==1||c.method==5) {
    double k=sign*c.alpha*(c.gate?gate(a):1)*scale;
    b[0]+=k*a.grad[1];
    b[1]-=k*a.grad[0];
  }
  return b;
}
using Mat=std::array<double,4>;
static Mat local_matrix(Point a,int sign,const Config& c) {
  if(c.method<5)
    return {1,0,0,1};
  double s=1-c.eta,D=c.metric,k=c.method==5?sign*c.alpha:0.;
  double g=c.gate?gate(a):1.,gp=c.gate?g*(5-a.u)/4:0.;
  // J_b=-D Hess(W)+sigma*alpha*E [g Hess(W)+g'_U grad(U) grad(W)^T].
  double S00=s*(g*a.H[0]+gp*a.grad[0]*a.grad[0]);
  double S01=s*(g*a.H[1]+gp*a.grad[0]*a.grad[1]);
  double S11=s*(g*a.H[2]+gp*a.grad[1]*a.grad[1]);
  Mat J= {-D*s*a.H[0]+k*S01,-D*s*a.H[1]+k*S11,
          -s*a.H[1]/D-k*S00,-s*a.H[2]/D-k*S01
         };
  Mat M= {1-.5*c.h*J[0],-.5*c.h*J[1],-.5*c.h*J[2],1-.5*c.h*J[3]};
  double det=M[0]*M[3]-M[1]*M[2],norm=0;
  for(double v:M) {
    norm=std::max(norm,std::abs(v));
  }
  // A deterministic endpoint-local fallback defines a globally usable Gaussian density.
  // No nonlinear solve, hidden root choice or clipped coordinate is used.
  if(!std::isfinite(det)||std::abs(det)<1e-6||norm>1e6)
    return {1,0,0,1};
  return M;
}
static double logq(Vec y,Vec x,Point a,int sign,const Config& c) {
  Vec b=drift(a,sign,c);
  double d=diffusivity(a,c);
  Mat M=local_matrix(a,sign,c);
  Vec delta{y[0]-x[0],y[1]-x[1]};
  double v=std::log(std::abs(M[0]*M[3]-M[1]*M[2]));
  for(int j=0; j<2; ++j) {
    double z=M[2*j]*delta[0]+M[2*j+1]*delta[1]-c.h*b[j];
    double D=(j==0?c.metric:1/c.metric)*d;
    v-=z*z/(4*c.h*D)+.5*std::log(4*std::acos(-1.)*c.h*D);
  }
  return v;
}

static double uniform(std::mt19937_64& r) {
  return std::generate_canonical<double,53>(r);
}
static double kinetic(Vec p,const Config& c) {
  return .5*(c.metric*p[0]*p[0]+p[1]*p[1]/c.metric);
}
static void verlet(Vec& q,Vec& p,Point& a,const Config& c,uint64_t& calls) {
  double s=1-c.eta;
  for(int j=0; j<2; ++j) {
    p[j]-=.5*c.h*s*a.grad[j];
    q[j]+=c.h*(j==0?c.metric:1/c.metric)*p[j];
  }
  a=evaluate(q,c);
  ++calls;
  for(int j=0; j<2; ++j) {
    p[j]-=.5*c.h*s*a.grad[j];
  }
}
// Negative infinity is a zero acceptance probability, not an invalid state.
// Positive infinity and NaN remain conservatively unqualified. RNG draw order is unchanged.
static bool qualify_log_ratio(State& s,bool ok,double lr) {
  if(!ok||std::isnan(lr)||lr==std::numeric_limits<double>::infinity()) {
    ++s.invalid;
    return false;
  }
  if(lr==-std::numeric_limits<double>::infinity()) {
    ++s.zero_log_acceptance;
  }
  return true;
}
static bool advance(State& s,Point& a,const Config& c) {
  Vec q=s.q,p=s.p;
  Point y;
  bool ok=true;
  double lr=0;
  if(c.method==4) {
    double e=std::exp(-c.gamma*c.h);
    for(int j=0; j<2; ++j) {
      double D=j==0?c.metric:1/c.metric;
      p[j]-=.5*c.h*(1-c.eta)*a.grad[j];
      q[j]+=.5*c.h*D*p[j];
      p[j]=e*p[j]+std::sqrt(-std::expm1(-2*c.gamma*c.h)/D)*s.normal(s.noise);
      q[j]+=.5*c.h*D*p[j];
    }
    y=evaluate(q,c);
    ++s.forces;
    for(int j=0; j<2; ++j) {
      p[j]-=.5*c.h*(1-c.eta)*y.grad[j];
    }
    if(!valid(y)||!finite(q)||!finite(p)) {
      throw std::runtime_error("unstable Langevin: no clipping");
    }
    s.q=q;
    s.p=p;
    a=y;
    ++s.step;
    ++s.accepted;
    return true;
  }
  if(c.method==3) {
    p= {s.normal(s.noise)/std::sqrt(c.metric),s.normal(s.noise)*std::sqrt(c.metric)};
    double h0=(1-c.eta)*a.u+kinetic(p,c);
    y=a;
    int n=c.length+(uniform(s.decisions)<.5?0:1);
    for(int j=0; j<n; ++j) {
      verlet(q,p,y,c,s.forces);
      if(!valid(y)||!finite(q)||!finite(p)) {
        ok=false;
        break;
      }
    }
    lr=h0-(1-c.eta)*y.u-kinetic(p,c);
  } else {
    Vec b=drift(a,s.sign,c),rhs{};
    double d=diffusivity(a,c);
    Mat M=local_matrix(a,s.sign,c);
    for(int j=0; j<2; ++j) {
      rhs[j]=c.h*b[j]+std::sqrt(2*c.h*d*(j==0?c.metric:1/c.metric))*s.normal(s.noise);
    }
    double det=M[0]*M[3]-M[1]*M[2];
    q[0]+=(M[3]*rhs[0]-M[1]*rhs[1])/det;
    q[1]+=(-M[2]*rhs[0]+M[0]*rhs[1])/det;
    y=evaluate(q,c);
    ++s.forces;
    ok=finite(q)&&valid(y);
    if(ok) {
      lr=-(1-c.eta)*(y.u-a.u)+logq(s.q,q,y,-s.sign,c)-logq(q,s.q,a,s.sign,c);
    }
  }
  ok=qualify_log_ratio(s,ok,lr);
  double u=uniform(s.decisions);
  bool accepted=ok&&std::log(u)<lr;
  if(accepted) {
    s.q=q;
    a=y;
    if(c.method==3)
      s.p= {-p[0],-p[1]};
    ++s.accepted;
  } else if(c.method==1||c.method==5) {
    s.sign=-s.sign;
  }
  ++s.step;
  return accepted;
}
static State initial(const Config& c) {
  State s;
  const Vec minima[3]= {{{-.5582236346,1.441725842}},{{.6234994049,.0280377585}},{{-.050010822,.4666941049}}};
  s.q=c.model==0?Vec{.2,-.3}:
      minima[c.seed%3];
  s.sign=c.seed%2?1:-1;
  s.noise.seed(c.seed);
  s.decisions.seed(c.seed^0xd1b54a32d192ed03ULL);
  s.p= {s.normal(s.noise)/std::sqrt(c.metric),s.normal(s.noise)*std::sqrt(c.metric)};
  return s;
}
static void save(const State& s,const Config& c,const std::string& path) {
  std::string tmp=path+".tmp";
  if(std::ifstream(tmp)||std::ifstream(path)) {
    throw std::runtime_error("checkpoint exists");
  }
  std::ofstream o(tmp);
  o<<std::setprecision(17)<<"GMD_M4_STATE_V3 "<<c.hash<<' '<<s.step<<' '<<s.forces<<' '
   <<s.accepted<<' '<<s.invalid<<' '<<s.zero_log_acceptance<<' '<<s.sign<<'\n';
  for(Vec v: {
        s.q,s.p
      })
    for(double z:v) {
      o<<z<<' ';
    }
  o<<'\n'<<s.previous_region;
  for(double z:s.sums) {
    o<<' '<<z;
  }
  o<<'\n'<<s.noise<<'\n'<<s.decisions<<'\n'<<s.normal<<'\n';
  o.close();
  if(!o||std::rename(tmp.c_str(),path.c_str())) {
    throw std::runtime_error("checkpoint write failed");
  }
}
static State restore(const Config& c,const std::string& path) {
  State s;
  std::ifstream in(path);
  std::string tag,extra;
  uint64_t hash=0;
  in>>tag>>hash>>s.step>>s.forces>>s.accepted>>s.invalid>>s.zero_log_acceptance>>s.sign;
  for(Vec* v: {
        &s.q,&s.p
      })
    for(double& z:*v) {
      in>>z;
    }
  in>>s.previous_region;
  for(double& z:s.sums) {
    in>>z;
  }
  in>>s.noise>>s.decisions>>s.normal;
  if(!in||(in>>extra)||tag!="GMD_M4_STATE_V3"||hash!=c.hash||s.step>c.cycles||
      !finite(s.q)||!finite(s.p)||(s.sign!=1&&s.sign!=-1)) {
    throw std::runtime_error("checkpoint mismatch/truncation");
  }
  return s;
}
int main(int argc,char** argv) {
  try {
    std::cout<<std::setprecision(17);
    if(argc==5 && std::string(argv[1])=="--acceptance") {
      double lr=std::stod(argv[2]),u=std::stod(argv[3]);
      bool input_ok=std::stoi(argv[4])!=0;
      if(!std::isfinite(u)||u<0||u>=1) {
        throw std::runtime_error("uniform domain");
      }
      State s;
      bool ok=qualify_log_ratio(s,input_ok,lr);
      std::cout<<(ok&&std::log(u)<lr)<<' '<<s.invalid<<' '<<s.zero_log_acceptance<<'\n';
      return 0;
    }

    if(argc>=2 && std::string(argv[1])=="--point") {
      if(argc!=5) {
        throw std::runtime_error("point CONFIG x y");
      }
      Config c=read(argv[2]);
      Point a=evaluate({std::stod(argv[3]),std::stod(argv[4])},c);
      std::cout<<a.u<<' '<<a.grad[0]<<' '<<a.grad[1]<<'\n';
      return 0;
    }
    if(argc>=2 && std::string(argv[1])=="--density") {
      if(argc!=8) {
        throw std::runtime_error("density CONFIG x y X Y sign");
      }
      Config c=read(argv[2]);
      Vec x{std::stod(argv[3]),std::stod(argv[4])},y{std::stod(argv[5]),std::stod(argv[6])};
      Point a=evaluate(x,c),b=evaluate(y,c);
      int sign=std::stoi(argv[7]);
      std::cout<<logq(y,x,a,sign,c)<<' '<<logq(x,y,b,-sign,c)<<'\n';
      return 0;
    }
    if(argc>=2 && std::string(argv[1])=="--map") {
      if(argc!=7) {
        throw std::runtime_error("map CONFIG x y px py");
      }
      Config c=read(argv[2]);
      Vec q{std::stod(argv[3]),std::stod(argv[4])},p{std::stod(argv[5]),std::stod(argv[6])};
      Point a=evaluate(q,c);
      uint64_t calls=0;
      for(int i=0; i<c.length; ++i) {
        verlet(q,p,a,c,calls);
      }
      std::cout<<q[0]<<' '<<q[1]<<' '<<-p[0]<<' '<<-p[1]<<'\n';
      return 0;
    }
    if(argc<4||argc>6) {
      throw std::runtime_error("CONFIG OUTPUT CHECKPOINT [STOP [RESTART]]");
    }
    Config c=read(argv[1]);
    uint64_t stop=argc>=5?std::stoull(argv[4]):c.cycles;
    if(stop>c.cycles) {
      throw std::runtime_error("stop exceeds cycles");
    }
    bool output=std::string(argv[2])!="-";
    if((output&&(std::ifstream(argv[2])||std::ifstream(std::string(argv[2])+".moments")))||std::ifstream(argv[3])) {
      throw std::runtime_error("output exists");
    }
    State s=argc==6?restore(c,argv[5]):initial(c);
    if(stop<s.step) {
      throw std::runtime_error("stop before checkpoint");
    }
    Point a=evaluate(s.q,c);
    if(!valid(a)) {
      throw std::runtime_error("invalid initial state");
    }
    uint64_t start=s.step,f0=s.forces,prod=0,acc0=s.accepted,inv0=s.invalid,z0=s.zero_log_acceptance,frames=0;
    std::ofstream out,moments;
    uint64_t block=std::max(uint64_t(1),(c.cycles-c.burn)/1024);
    if(output) {
      out.open(argv[2],std::ios::binary);
      moments.open(std::string(argv[2])+".moments",std::ios::binary);
    }
    double t=double(std::clock())/CLOCKS_PER_SEC,pt=0;
    if(s.step>=c.burn) {
      pt=t;
    }
    while(s.step<stop) {
      uint64_t before=s.forces;
      bool accepted=advance(s,a,c);
      if(s.step>c.burn) {
        prod+=s.forces-before;
        int region=s.q[1]>=1?0:(s.q[0]>=0?1:2);
        double w=std::exp(-c.eta*a.u);
        s.sums[0]+=1;
        s.sums[1]+=w;
        if(region==0) {
          s.sums[2]+=w;
        }
        if(region==1) {
          s.sums[3]+=w;
        }
        s.sums[4]+=w*s.q[0];
        s.sums[5]+=w*s.q[1];
        s.sums[6]+=w*a.u;
        s.sums[7+region]+=1;
        if(s.previous_region>=0 && region!=s.previous_region) {
          s.sums[10]+=1;
        }
        s.sums[11]+=w*w;
        s.sums[12]+=accepted;
        s.previous_region=region;
        if(uint64_t(s.sums[0])==block || s.step==c.cycles) {
          if(output) {
            moments.write(reinterpret_cast<char*>(s.sums.data()),13*sizeof(double));
          }
          s.sums.fill(0);
        }
      }
      if(s.step==c.burn) {
        pt=double(std::clock())/CLOCKS_PER_SEC;
      }
      if(s.step>c.burn&&(s.step-c.burn)%c.stride==0) {
        double row[6]= {double(s.step),s.q[0],s.q[1],a.u,double(s.sign),double(accepted)};
        if(output) {
          out.write(reinterpret_cast<char*>(row),sizeof(row));
        }
        ++frames;
      }
    }
    double end=double(std::clock())/CLOCKS_PER_SEC;
    if(output) {
      out.close();
      moments.close();
      if(!out||!moments) {
        throw std::runtime_error("output failed");
      }
    }
    save(s,c,argv[3]);
    std::cout<<"{\"cycles\":"<<s.step-start<<",\"forces\":"<<s.forces-f0<<",\"cache_forces\":1,\"production_forces\":"<<prod
             <<",\"accepted\":"<<s.accepted-acc0<<",\"invalid\":"<<s.invalid-inv0<<",\"zero_log_acceptance_rejections\":"<<s.zero_log_acceptance-z0<<",\"frames\":"<<frames
             <<",\"cpu_seconds\":"<<end-t<<",\"production_cpu_seconds\":"<<(pt?end-pt:0)<<"}\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
  }
}
