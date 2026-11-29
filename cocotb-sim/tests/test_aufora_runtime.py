"""Resource retry and completion behavior of the original CGRA runtime."""
from pathlib import Path
import os
import pytest
from cuda_lut.runtime.scheduler import CycleScheduler, Task
AUFORA = Path(os.environ.get('AUFORA_ROOT',Path(__file__).resolve().parents[2])).resolve()

def drive(scheduler,coroutine):
    root=Task(scheduler,coroutine,supervised=True)
    try:
        while not root.done:
            scheduler.drain()
            if root.done:break
            due=scheduler.next_deadline()
            if due is None:raise RuntimeError('deadlock')
            scheduler.advance(due-scheduler.cycles)
        if root.error:raise root.error
        return root.value
    finally:scheduler.close()

@pytest.mark.parametrize('release_ns',[60,100])
def test_original_runtime_resource_retry_does_not_duplicate(release_ns):
    import sys,importlib
    server=AUFORA/'cocotb-sim/server'
    if not server.exists():pytest.skip('AuFORA required')
    sys.path.insert(0,str(server));shim=importlib.import_module('sim_scheduler')
    runtime=importlib.import_module('test_runif');s=CycleScheduler();available=False;seen=[]
    async def main():
        nonlocal available
        manager=runtime.StreamScheduler(queue_num=3)
        def fit(value):
            if not available:return False
            seen.append(value);return True
        manager.add_device(0,fit)
        event=await manager.put(0,('request',))
        await s.timer(release_ns)
        assert sum(map(len,manager._task_queue))==1
        available=True;manager.device_state_update(0)
        await event.wait()
        assert not any(manager._task_queue)
    with shim.use_backend(s):drive(s,main())
    assert seen==['request']

def test_original_runtime_completion_timeout_cleans_poll_count():
    import sys,importlib,logging
    from types import SimpleNamespace
    server=AUFORA/'cocotb-sim/server'
    if not server.exists():pytest.skip('AuFORA required')
    sys.path.insert(0,str(server));shim=importlib.import_module('sim_scheduler')
    module=importlib.import_module('test_runif');s=CycleScheduler()
    runtime=module.DeviceRuntime.__new__(module.DeviceRuntime)
    reg=module.DeviceExeRegInfo(exe_reg=bytes(4))
    runtime._device_exereg=[reg]
    runtime._device_managers=[SimpleNamespace(device=SimpleNamespace(reg_cfg_en_tile_reglength=4))]
    runtime._device_fetch_exereg_interval=2;runtime.log=logging.getLogger('timeout-test')
    handler=SimpleNamespace(device_id=0,total_tiles=1,offset_starting_tile=0,stream_id=0)
    async def updates():
        while True:
            reg.resp_time=s.get_sim_time();await s.timer(2)
    async def main():
        s.start_soon(updates())
        with pytest.raises(TimeoutError,match='execution timeout'):
            await runtime.finish_execution(handler)
        assert reg.need_count==0
    with shim.use_backend(s):drive(s,main())

