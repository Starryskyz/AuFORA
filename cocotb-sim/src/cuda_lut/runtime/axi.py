"""Byte-oriented AXI4 INCR burst master, CPU reference and CUDA execution.

Transfers split at 4 KiB and 256-beat boundaries. Narrow/unaligned transfers
use AXI byte lanes; a lane has one outstanding burst, with independent AW/W.
"""
from dataclasses import dataclass
import math
import numpy as np

from .axilite import (AxiLiteDriver, AxiLiteResult, AxiLiteProtocolError,
                     _integer, Wait)


@dataclass(frozen=True)
class BurstWrite:
    address: int
    data: bytes
    size: int | None = None
    axi_id: int = 0
    address_delay: int = 0
    data_delay: int = 0
    response_delay: int = 0


@dataclass(frozen=True)
class BurstRead:
    address: int
    length: int
    size: int | None = None
    axi_id: int = 0
    address_delay: int = 0
    response_delay: int = 0


AIN = ('awid','awaddr','awlen','awsize','awburst','awvalid',
       'wdata','wstrb','wlast','wvalid','bready',
       'arid','araddr','arlen','arsize','arburst','arvalid','rready')
AOUT = ('awready','wready','bid','bresp','bvalid','arready','rid','rdata','rresp','rlast','rvalid')


def aufora_axi_ports():
    names = {}
    for name in AIN+AOUT:
        channel = name[:2] if name.startswith(('aw','ar')) else name[0]
        field = name[len(channel):]
        names[name] = f'io_s_axi_{channel}_'+(field if field in ('valid','ready') else 'bits_'+field)
    return names


class _AxiLayout:
    def __init__(self,nl,prefix,ports,reset_signal,high):
        ip,op = dict(nl.inputs),dict(nl.outputs)
        self.imap = {b:i for i,b in enumerate(nl.input_bits)}
        self.input_ports = ip
        self.names = {n:f'{prefix}_{n}' for n in AIN+AOUT}
        if set(ports or {})-set(self.names): raise ValueError('unknown AXI signal mapping')
        self.names.update(ports or {})
        omap,offset={},0
        for name,bits in nl.outputs:
            omap[name]=list(range(offset,offset+len(bits))); offset+=len(bits)
        self.ins,self.outs={},{}
        for n in AIN:
            name=self.names[n]
            if name not in ip or any(b not in self.imap for b in ip[name]):
                raise ValueError(f'missing directional AXI input {name}')
            self.ins[n]=[self.imap[b] for b in ip[name]]
        for n in AOUT:
            if self.names[n] not in op: raise ValueError(f'missing AXI output {self.names[n]}')
            self.outs[n]=omap[self.names[n]]
        self.aw,self.dw,self.iw = map(lambda n:len(self.ins[n]),('awaddr','wdata','awid'))
        self.sw=self.dw//8
        if not (1<=self.aw<=32 and 1<=self.iw<=32 and 1<=self.sw<=128
                and self.dw==self.sw*8 and self.sw&(self.sw-1)==0):
            raise ValueError('AXI requires 1..32 address/ID bits and a power-of-two 1..128-byte bus')
        widths=dict(awid=self.iw,arid=self.iw,bid=self.iw,rid=self.iw,awaddr=self.aw,araddr=self.aw,
                    awlen=8,arlen=8,awsize=3,arsize=3,awburst=2,arburst=2,
                    wdata=self.dw,rdata=self.dw,wstrb=self.sw,bresp=2,rresp=2)
        for n,bits in (self.ins|self.outs).items():
            if len(bits)!=widths.get(n,1): raise ValueError(f'AXI width mismatch for {n}')
        owned=[b for bits in self.ins.values() for b in bits]
        if len(set(owned))!=len(owned): raise ValueError('AXI master inputs overlap')
        self.owned={self.names[n] for n in AIN}
        # Optional sideband inputs default to zero and belong to this master.
        for ch in ('aw','ar'):
            for field in ('lock','cache','prot','qos','region','user'):
                name=(f'{prefix}_{ch}{field}' if not ports else
                      self.names[ch+'addr'].replace('bits_addr','bits_'+field))
                if name in ip: self.owned.add(name)
        self.reset=-1
        if reset_signal:
            if reset_signal not in ip or len(ip[reset_signal])!=1 or ip[reset_signal][0] not in self.imap:
                raise ValueError('reset must be a one-bit input')
            self.reset=self.imap[ip[reset_signal][0]]
            if self.reset in owned: raise ValueError('reset overlaps AXI signals')
            self.owned.add(reset_signal)
        self.high=int(high)
        self.ni,self.no=nl.n_input,offset
        self.meta=[self.aw,self.dw,self.sw,self.iw,self.ni,self.no,self.reset,self.high]
        self.meta += [i for n in AIN for i in self.ins[n]]+[i for n in AOUT for i in self.outs[n]]


def _compile(programs,batch,L):
    programs=[list(p) for p in programs]
    if len(programs)!=batch: raise ValueError('one AXI program per batch lane required')
    rows,write,strobes,maps=[],[],[],[]
    for commands in programs:
        desc,wd,ws,mapping=[],[],[],[]
        for cmd in commands:
            parts=[]
            if isinstance(cmd,Wait):
                n=_integer(cmd.cycles,'wait cycles')
                if not n: raise ValueError('Wait requires positive cycles')
                desc.append([3,0,0,0,0,0,0,0,0,n]); mapping.append(parts); continue
            if not isinstance(cmd,(BurstRead,BurstWrite)): raise TypeError('unsupported AXI command')
            address=_integer(cmd.address,'address',(1<<L.aw)-1)
            payload=bytes(cmd.data) if isinstance(cmd,BurstWrite) else b''
            length=len(payload) if isinstance(cmd,BurstWrite) else _integer(cmd.length,'length')
            if address+length>(1<<L.aw): raise ValueError('transfer overflows AXI address space')
            size=int(math.log2(L.sw)) if cmd.size is None else _integer(cmd.size,'size',int(math.log2(L.sw)))
            ident=_integer(cmd.axi_id,'axi_id',(1<<L.iw)-1)
            ad=_integer(cmd.address_delay,'address_delay')
            wdelay=_integer(cmd.data_delay,'data_delay') if isinstance(cmd,BurstWrite) else 0
            rdelay=_integer(cmd.response_delay,'response_delay')
            consumed=0; step=1<<size
            while consumed<length:
                a=address+consumed; mis=a%step
                count=min(length-consumed,4096-a%4096,256*step-mis)
                beats=(mis+count+step-1)//step; base=len(wd); pc=len(desc)
                wd.extend([[0]*L.sw for _ in range(beats)])
                ws.extend([[0]*L.sw for _ in range(beats)])
                positions=[]
                for j in range(count):
                    beat=(mis+j)//step; lane=(a+j)%L.sw
                    positions.append((base+beat,lane))
                    if payload:
                        wd[base+beat][lane]=payload[consumed+j]; ws[base+beat][lane]=1
                desc.append([1 if isinstance(cmd,BurstWrite) else 2,a,beats,size,ident,base,
                             ad,wdelay,rdelay,0])
                parts.append((pc,positions)); consumed+=count
            mapping.append(parts)
        rows.append(desc);write.append(wd);strobes.append(ws);maps.append(mapping)
    slots=max(map(len,rows),default=0)+1
    beats=max(1,max(map(len,write),default=0))
    code=np.zeros((batch,slots,10),np.int64)
    data=np.zeros((batch,beats,L.sw),np.uint8); mask=np.zeros_like(data)
    for b in range(batch):
        if rows[b]: code[b,:len(rows[b])]=rows[b]
        if write[b]: data[b,:len(write[b])]=write[b]; mask[b,:len(write[b])]=strobes[b]
    return programs,code,data,mask,maps


class _NumpyAxiMaster:
    # PC, age, AW accepted, W beat, AR accepted, R beat, cycle, stopped, reset left, first response error
    def __init__(self,code,data,mask,base,L,reset_cycles,timeout):
        self.code,self.data,self.mask,self.base,self.layout,self.timeout=code,data,mask,base,L,timeout
        self.inputs=base.copy();self.state=np.zeros((len(code),10),np.int64);self.state[:,8]=reset_cycles
        self.records=np.zeros((*code.shape[:2],4),np.int64);self.read_data=np.zeros_like(data)
        self.read_resp=np.zeros(data.shape[:2],np.uint8)
    def prepare(self):
        L=self.layout;self.inputs[:]=self.base
        for b,s in enumerate(self.state):
            if s[8]: self.inputs[b,L.reset]=L.high;continue
            c=self.code[b,s[0]]
            if s[7] or c[0] not in (1,2): continue
            vals={}
            if c[0]==1:
                vals=dict(awid=c[4],awaddr=c[1],awlen=c[2]-1,awsize=c[3],awburst=1,
                          awvalid=(not s[2] and s[1]>=c[6]),wvalid=(s[3]<c[2] and s[1]>=c[7]),
                          wlast=s[3]==c[2]-1,bready=s[1]>=c[8])
                if s[3]<c[2]:
                    vals['wdata']=int.from_bytes(self.data[b,c[5]+s[3]].tobytes(),'little')
                    vals['wstrb']=sum(int(v)<<j for j,v in enumerate(self.mask[b,c[5]+s[3]]))
            else:
                vals=dict(arid=c[4],araddr=c[1],arlen=c[2]-1,arsize=c[3],arburst=1,
                          arvalid=(not s[4] and s[1]>=c[6]),rready=s[1]>=c[8])
            for name,value in vals.items():
                for j,col in enumerate(L.ins[name]): self.inputs[b,col]=(int(value)>>j)&1
        return self.inputs
    def observe(self,po):
        L=self.layout
        for b,s in enumerate(self.state):
            s[6]+=1
            if s[8]:s[8]-=1;continue
            pc,age,aw,wb,ar,rb=s[:6];c=self.code[b,pc]
            if s[7] or not c[0]:continue
            def out(n):return sum(int(po[b,k])<<j for j,k in enumerate(L.outs[n]))
            def inp(n):return sum(int(self.inputs[b,k])<<j for j,k in enumerate(L.ins[n]))
            status,resp=0,0
            if c[0]==3:
                if age+1>=c[9]:status=1
            elif c[0]==1:
                if out('bvalid') and (not aw or wb!=c[2] or out('bid')!=c[4]):status=4
                elif out('bvalid') and inp('bready'):resp=out('bresp');status=2 if resp else 1
                s[2]|=inp('awvalid') & out('awready')
                s[3]+=inp('wvalid') & out('wready')
            else:
                if out('rvalid') and (not ar or out('rid')!=c[4] or out('rlast')!=(rb==c[2]-1)):status=4
                elif out('rvalid') and inp('rready'):
                    idx=c[5]+rb;value=out('rdata');resp=out('rresp')
                    self.read_data[b,idx]=list(value.to_bytes(L.sw,'little'))
                    self.read_resp[b,idx]=resp
                    if resp and not s[9]:s[9]=resp
                    s[5]+=1
                    if rb==c[2]-1:resp=int(s[9]);status=2 if resp else 1
                s[4]|=inp('arvalid') & out('arready')
            if not status and c[0]!=3 and age+1>=self.timeout:status=3
            if status:
                self.records[b,pc]=[0,resp,status,s[6]]
                if status==1:s[:6]=[pc+1,0,0,0,0,0];s[9]=0
                else:s[7]=status
            else:s[1]+=1
    def finished(self):
        return all(not s[8] and (s[7] or not self.code[b,s[0],0]) for b,s in enumerate(self.state))
    def snapshot(self):return self.records.copy(),int(self.state[0,6]),self.read_data.copy(),self.read_resp.copy()


@dataclass
class AxiResult:
    records:np.ndarray
    programs:list
    maps:list
    data:np.ndarray
    responses:np.ndarray
    elapsed_cycles:int
    def check(self):
        dummy=[[None]*self.records.shape[1] for _ in self.programs]
        AxiLiteResult(self.records,dummy,self.elapsed_cycles).check()
    def read(self,lane,command):
        if not isinstance(self.programs[lane][command],BurstRead):raise ValueError('not a read command')
        result=bytearray()
        for pc,positions in self.maps[lane][command]:
            if self.records[lane,pc,2]!=1:raise RuntimeError('AXI read not successful')
            result.extend(int(self.data[lane,beat,byte]) for beat,byte in positions)
        return bytes(result)


class AxiDriver(AxiLiteDriver):
    def __init__(self,sim,programs,*,prefix='axi',ports=None,reset_signal=None,
                 reset_cycles=0,reset_active_high=True,static_inputs=None,transaction_timeout=10000):
        self.sim=sim;L=self.layout=_AxiLayout(sim.nl,prefix,ports,reset_signal,reset_active_high)
        reset_cycles=_integer(reset_cycles,'reset_cycles');timeout=_integer(transaction_timeout,'timeout')
        if not timeout or (reset_cycles and L.reset<0):raise ValueError('positive timeout/reset signal required')
        self.programs,code,data,mask,self.maps=_compile(programs,sim.batch,L)
        base=np.zeros((sim.batch,L.ni),np.uint8)
        if L.reset>=0:base[:,L.reset]=1-L.high
        for name,values in (static_inputs or {}).items():
            if name not in L.input_ports or name in L.owned:raise ValueError(f'invalid static input {name}')
            vals=np.broadcast_to(np.asarray(values),(sim.batch,))
            bits=L.input_ports[name]
            vals=[_integer(v,name,(1<<len(bits))-1) for v in vals]
            for j,bit in enumerate(bits):
                if bit not in L.imap:raise ValueError('cannot drive clock')
                base[:,L.imap[bit]]=[(v>>j)&1 for v in vals]
        self.cuda=str(getattr(sim,'device','')).startswith('cuda')
        if self.cuda:
            from ..kernels.axi import CudaAxiMaster
            self.master=CudaAxiMaster(code,data,mask,base,L,reset_cycles,timeout,sim.device)
        else:self.master=_NumpyAxiMaster(code,data,mask,base,L,reset_cycles,timeout)
    def result(self):
        records,cycles,data,responses=self.master.snapshot()
        return AxiResult(records[:,:-1],self.programs,self.maps,data,responses,cycles)
