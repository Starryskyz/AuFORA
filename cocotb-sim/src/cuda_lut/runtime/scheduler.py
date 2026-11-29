"""Deterministic coroutine scheduler driven by simulation cycles, never wall time.

Supports the Event/Lock/Queue/Timer/task subset used by AuFORA's DeviceRuntime.
It is deliberately not a general cocotb/GPI implementation.
"""
from collections import deque
import heapq
import math
from types import SimpleNamespace

class Cancelled(Exception):pass

class Future:
    def __init__(self,scheduler):
        self.scheduler=scheduler;self.done=False;self.value=None;self.error=None;self.callbacks=[]
    def __await__(self):
        if not self.done:yield self
        if self.error is not None:raise self.error
        return self.value
    def wait(self):return self
    def add_done_callback(self,callback):
        if self.done:callback(self)
        else:self.callbacks.append(callback)
    def set_result(self,value=None):self._finish(value,None)
    def set_exception(self,error):self._finish(None,error)
    def _finish(self,value,error):
        if self.done:return
        self.done=True;self.value=value;self.error=error
        callbacks,self.callbacks=self.callbacks,[]
        for callback in callbacks:callback(self)
    def cancel(self):self.set_exception(Cancelled())

class Task(Future):
    def __init__(self,scheduler,coro,supervised=False):
        super().__init__(scheduler);self.iterator=coro.__await__();self.supervised=supervised
        self.waiting=None;scheduler.tasks.add(self);scheduler.ready.append((self,None,None))
    def advance(self,value,error):
        if self.done:return
        try:
            awaited=self.iterator.throw(error) if error else self.iterator.send(value)
            if not isinstance(awaited,Future):raise TypeError(f'unsupported coroutine trigger {awaited!r}')
            self.waiting=awaited
            def resume(f):
                if not self.done and self.waiting is f:
                    self.waiting=None;self.scheduler.ready.append((self,f.value,f.error))
            awaited.add_done_callback(resume)
        except StopIteration as result:self.set_result(result.value)
        except BaseException as exc:self.set_exception(exc)
    def _finish(self,value,error):
        super()._finish(value,error)
        self.scheduler.tasks.discard(self)
        if error is not None and not isinstance(error,Cancelled) and not self.supervised:
            self.scheduler.failures.append(error)
    def cancel(self):
        if not self.done:
            self.waiting=None;self.scheduler.ready.append((self,None,Cancelled()))
    kill=cancel

class Event:
    def __init__(self,scheduler):self.scheduler=scheduler;self.flag=False;self.waiters=[]
    def is_set(self):return self.flag
    def clear(self):self.flag=False
    def set(self,data=None):
        self.flag=True;waiters,self.waiters=self.waiters,[]
        for waiter in waiters:waiter.set_result(data)
    def wait(self):
        future=Future(self.scheduler)
        if self.flag:future.set_result()
        else:self.waiters.append(future)
        return future

class Lock:
    def __init__(self,scheduler):self.scheduler=scheduler;self.locked=False;self.waiters=deque()
    async def acquire(self):
        if self.locked:
            f=Future(self.scheduler);self.waiters.append(f)
            try:await f
            except BaseException:
                if f in self.waiters:self.waiters.remove(f)
                elif f.done and self.locked:self.release()
                raise
        else:self.locked=True
        return self
    def release(self):
        if not self.locked:raise RuntimeError('release of unlocked lock')
        while self.waiters:
            f=self.waiters.popleft()
            if not f.done:f.set_result();return
        self.locked=False
    async def __aenter__(self):return await self.acquire()
    async def __aexit__(self,*args):self.release()

class Queue:
    def __init__(self,scheduler,maxsize=0):
        self.scheduler=scheduler;self.maxsize=maxsize;self.items=deque();self.getters=deque();self.putters=deque()
    def empty(self):return not self.items
    def qsize(self):return len(self.items)
    async def put(self,item):
        while self.maxsize and len(self.items)>=self.maxsize:
            f=Future(self.scheduler);self.putters.append(f)
            try:await f
            finally:
                if f in self.putters:self.putters.remove(f)
        while self.getters:
            f=self.getters.popleft()
            if not f.done:f.set_result(item);return
        self.items.append(item)
    async def get(self):
        if self.items:
            item=self.items.popleft()
            while self.putters:
                f=self.putters.popleft()
                if not f.done:f.set_result();break
            return item
        f=Future(self.scheduler);self.getters.append(f)
        try:return await f
        finally:
            if f in self.getters:self.getters.remove(f)

class CycleScheduler:
    def __init__(self,period_ns=2):
        if period_ns<=0:raise ValueError('positive clock period required')
        self.period_ns=period_ns;self.cycles=0;self.ready=deque();self.timers=[];self.sequence=0
        self.tasks=set();self.failures=[];self.closing=False
        self.triggers=SimpleNamespace(Event=lambda:Event(self),Lock=lambda:Lock(self),
            Timer=self.timer,with_timeout=self.with_timeout)
        self.queue=SimpleNamespace(Queue=lambda maxsize=0:Queue(self,maxsize))
        self.utils=SimpleNamespace(get_sim_time=self.get_sim_time)
    def future(self):return Future(self)
    def start_soon(self,coro):
        if self.closing:coro.close();raise Cancelled()
        return Task(self,coro)
    def timer(self,delay,units='ns',unit=None):
        units=unit or units
        scale={'ns':1,'us':1000,'ms':1000000,'s':1000000000,'ps':.001,'step':self.period_ns}
        if units not in scale or delay<0:raise ValueError('invalid simulation timer')
        f=Future(self);deadline=self.cycles+max(1,math.ceil(delay*scale[units]/self.period_ns))
        self.sequence+=1;heapq.heappush(self.timers,(deadline,self.sequence,f));return f
    def get_sim_time(self,units='ns'):
        return self.cycles*self.period_ns/{'ns':1,'us':1000,'ms':1000000,'s':1000000000,'ps':.001}[units]
    async def with_timeout(self,awaitable,timeout_time,timeout_unit='ns'):
        child=Task(self,awaitable,supervised=True);timer=self.timer(timeout_time,timeout_unit);race=Future(self)
        def complete(f):
            if not race.done:
                if f.error is not None:race.set_exception(f.error)
                else:race.set_result(f.value)
        child.add_done_callback(complete)
        timer.add_done_callback(lambda _:race.set_exception(TimeoutError('simulation timeout')) if not race.done else None)
        try:return await race
        finally:
            if not timer.done:timer.cancel()
            if not child.done:child.cancel()
    def drain(self):
        operations=0
        while self.ready:
            task,value,error=self.ready.popleft();task.advance(value,error);operations+=1
            if self.failures:raise self.failures.pop(0)
            if operations>1000000:raise RuntimeError('coroutines did not yield simulation time')
    def next_deadline(self):
        while self.timers and self.timers[0][2].done:heapq.heappop(self.timers)
        return self.timers[0][0] if self.timers else None
    def advance(self,cycles):
        self.cycles+=cycles
        while self.timers and self.timers[0][0]<=self.cycles:
            _,_,future=heapq.heappop(self.timers)
            if not future.done:future.set_result()
    def close(self):
        self.closing=True
        for task in list(self.tasks):task.cancel()
        try:self.drain()
        finally:
            for task in list(self.tasks):
                try:task.iterator.close()
                except (RuntimeError,Cancelled):pass
            self.tasks.clear();self.ready.clear();self.timers.clear()
