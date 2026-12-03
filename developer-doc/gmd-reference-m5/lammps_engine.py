"""Small serial official LAMMPS C-API evaluator; no implicit atom/state ownership."""
from pathlib import Path
import ctypes as ct
import time
import numpy as np

class LammpsEngine:
    _active=False
    def __init__(self,library,commands,natoms,reset_commands=()):
        if LammpsEngine._active:raise RuntimeError('One xTB adapter per process is required')
        self.lib=ct.CDLL(str(Path(library).resolve()),mode=ct.RTLD_LOCAL)
        api={
          'lammps_open_no_mpi':(ct.c_void_p,[ct.c_int,ct.POINTER(ct.c_char_p),ct.c_void_p]),
          'lammps_close':(None,[ct.c_void_p]),
          'lammps_command':(ct.c_char_p,[ct.c_void_p,ct.c_char_p]),
          'lammps_get_thermo':(ct.c_double,[ct.c_void_p,ct.c_char_p]),
          'lammps_gather_atoms':(None,[ct.c_void_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_void_p]),
          'lammps_scatter_atoms':(None,[ct.c_void_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_void_p]),
          'lammps_has_error':(ct.c_int,[ct.c_void_p]),
          'lammps_get_last_error_message':(ct.c_int,[ct.c_void_p,ct.c_char_p,ct.c_int]),
        }
        for name,(ret,args) in api.items():
            f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
        args=[b'gmd-evaluator',b'-screen',b'none',b'-log',b'none',b'-nocite']
        self.handle=self.lib.lammps_open_no_mpi(len(args),(ct.c_char_p*len(args))(*args),None)
        if not self.handle:raise RuntimeError('LAMMPS open failed')
        LammpsEngine._active=True;self.natoms=natoms;self.calls=0;self.wall=0.;self.reset_commands=tuple(reset_commands)
        for command in commands:self.command(command)
        ids=self.gather('id',1,integer=True)
        if not np.array_equal(ids,np.arange(1,natoms+1)):raise ValueError('Contiguous sorted IDs required')
    def check(self):
        if self.lib.lammps_has_error(self.handle):
            buf=ct.create_string_buffer(4096);self.lib.lammps_get_last_error_message(self.handle,buf,len(buf))
            raise RuntimeError(buf.value.decode(errors='replace'))
    def command(self,command):
        self.lib.lammps_command(self.handle,command.encode());self.check()
    def gather(self,name,count=3,integer=False):
        out=np.empty((self.natoms,count),dtype=np.int32 if integer else np.float64)
        self.lib.lammps_gather_atoms(self.handle,name.encode(),0 if integer else 1,count,out.ctypes.data);self.check()
        return out[:,0] if count==1 else out
    def scatter(self,name,value,count=3,integer=False):
        value=np.ascontiguousarray(value,dtype=np.int32 if integer else np.float64)
        if value.size!=self.natoms*count or not np.isfinite(value).all():raise ValueError('Invalid scattered state')
        self.lib.lammps_scatter_atoms(self.handle,name.encode(),0 if integer else 1,count,value.ctypes.data);self.check()
    def evaluate(self,q,cold=False):
        started=time.perf_counter();q=np.asarray(q).reshape(self.natoms,3)
        self.scatter('x',q)
        if cold:
            for c in self.reset_commands:self.command(c)
        self.command('run 0 pre yes post no')
        energy=self.lib.lammps_get_thermo(self.handle,b'pe');self.check();force=self.gather('f')
        actual=self.gather('x')
        if not np.isfinite(energy) or not np.isfinite(force).all():raise FloatingPointError('Nonfinite xTB energy/force')
        if not np.array_equal(actual,q):raise RuntimeError('Unexpected coordinate mutation/wrapping')
        self.calls+=1;self.wall+=time.perf_counter()-started
        return float(energy),force
    def close(self):
        if getattr(self,'handle',None):self.lib.lammps_close(self.handle);self.handle=None;LammpsEngine._active=False
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
