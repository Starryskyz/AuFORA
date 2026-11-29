"""Scheduling boundary shared by native cocotb and cycle-based backends.

Native cocotb remains the default. A CUDA LUT session binds its own scheduler
only while running its coroutines; no global cocotb modules are monkey-patched.
"""
from contextvars import ContextVar
from contextlib import contextmanager
import importlib

_backend=ContextVar('aufora_sim_scheduler',default=None)

@contextmanager
def use_backend(backend):
    token=_backend.set(backend)
    try:yield
    finally:_backend.reset(token)

class _Namespace:
    def __init__(self,name):self.name=name
    def __getattr__(self,name):
        active=_backend.get()
        target=getattr(active,self.name) if active is not None else importlib.import_module('cocotb.'+self.name)
        return getattr(target,name)

triggers=_Namespace('triggers')
queue=_Namespace('queue')
utils=_Namespace('utils')

def start_soon(coroutine):
    active=_backend.get()
    return active.start_soon(coroutine) if active is not None else importlib.import_module('cocotb').start_soon(coroutine)
