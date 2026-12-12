"""Independent signed arithmetic oracle and cycle-by-cycle stimuli."""
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random
import struct
import sys

from capture import capture

LUT = [round(32768*2**(-i/128)) for i in range(128)]


def table(rom):
    if rom:
        raw = Path(rom).read_bytes()
        text_size, = struct.unpack_from("<H",raw,26)
        words = struct.unpack_from("<128H",raw,len(raw)-text_size-32-256)
        if list(words) != LUT:
            raise ValueError("fixed ROM has an unexpected exponential table")
    Path("table.hex").write_text("".join(
        f"{LUT[k+1]:04x}{LUT[k]:04x}\n" for k in range(0,128,2)))



def signed(x, bits):
    if not -(1 << (bits-1)) <= x < (1 << (bits-1)):
        raise OverflowError((bits,x))
    return x % (1 << bits)


def packed(xs, bits):
    return sum(signed(x,bits) << (j*bits) for j,x in enumerate(xs))


def clip(x):
    return max(-32768,min(32767,x))


def rounded(v, d):
    # Nearest integer, ties toward +infinity. Python // floors negatives.
    return clip((v+d//2)//d)


class Stimulus:
    def __init__(self):
        self.next = 0
        self.commands = defaultdict(dict)
        self.corrections = 0
        self.normalizations = 0

    def put(self, edge, **kwargs):
        row = self.commands[edge]
        if row.keys() & kwargs.keys():
            raise AssertionError((edge,row,kwargs))
        row.update(kwargs)

    def product(self, edge, a, b, use_dot=False):
        self.put(edge, mult=1, a=signed(a,32), b=signed(b,18), use_dot=int(use_dot))
        self.put(edge+2, product=(1<<50) | signed(a*b,50))

    def exponent(self, edge, delta, output, h=0, first=True):
        self.product(edge,delta,47274)
        divisor = 1 << (17 if output else 16)
        u = (delta*47274 + divisor//2)//divisor
        scale = 1 << (u//128)
        value = ((LUT[u%128] << (15 if output else 0))+scale//2)//scale
        self.put(edge+3,post=1,post_op=2 if output else 1,post_head=h,
                 post_first=int(first),lut_ref=64+u%128//2)
        self.put(edge+5,mass_ref=(1<<31)|value)
        return value

    def normalize(self, edge, v, d, use_sum=False):
        if not (127*32768 <= d <= 127*32768*256 and abs(v) <= 32768*d):
            raise ValueError("Expected legal attention operands")
        inv = (1<<46)//d
        self.put(edge, norm=1, raw=signed(v,48), divisor=d, reciprocal=inv, use_sum=int(use_sum))
        for i in range(10):
            self.put(edge+i, norm_ref=1<<17)
        self.put(edge+10, norm_ref=(1<<16) | signed(rounded(v,d),16))
        # Count cases that exercise the correction. Expected values above are
        # independent direct quotients, with no reciprocal implementation.
        n = abs(v)+(d-int(v<0))//2
        self.corrections += n//d != (n*inv)>>46
        self.normalizations += 1

    def probes(self):
        # Flush an in-flight unit of each type.
        self.put(0,reset=1)
        self.put(1,mult=1,a=21,b=7,valid=1,op=1,slot=0)
        self.put(2,norm=1,raw=1,divisor=127*32768,reciprocal=1<<24,
                 norm_ref=1<<17,valid=1,op=1,slot=1)
        self.put(3,reset=1)
        self.next=4
        rng = random.Random(3107)
        def bounds(n):
            return [-(1<<(n-1)), -(1<<(n-1))+1, -1, 0, 1, (1<<(n-1))-1]
        for a,b in itertools.product(bounds(32),bounds(18)):
            self.product(self.next,a,b)
            self.next+=1
        for _ in range(1024):
            self.product(self.next,rng.randint(-2**31,2**31-1),rng.randint(-2**17,2**17-1))
            self.next+=1+rng.randrange(2)
        for a in [-2**31,-66584576,-1,0,1,66584576,2**31-1]:
            for b in [1,32768]:
                self.product(self.next,a,b)
                score = clip((a*b*129+(1<<27))>>28)
                self.put(self.next+3,post=1,post_op=0,score_ref=(1<<16)|signed(score,16))
                self.next+=1
        for output in (False,True):
            for delta in [*range(256),*range(256,12000,47),65535]:
                self.exponent(self.next,delta,output)
                self.next+=1
        self.next+=6
        # Dot endpoints and bubbles. Include signed -128, even though the KV
        # quantizer generates only -127..127. PV keeps to the decoder range.
        q = [[-32768]*16,[32767]*16,[-32768,32767]*8,
             [rng.randint(-32768,32767) for _ in range(16)]]
        self.load(q)
        for k in ([-128]*16, [127]*16, [-128,127]*8):
            for h in range(4):
                self.dot(self.next,h,k,q[h],bubble=h%2)
                self.next+=2+h%2
        # Two consecutive updates to each half. Make every carry transition
        # visible before testing the 256-slot maximum accumulation.
        alphas = [0,32767,32768,65535,65536,98304,2**30-1,2**30]
        sums = [0]*64
        codes = [-127,127,-1,1,0,16,64,-63]*2
        for p,a in enumerate(alphas):
            for h in range(4):
                for half in range(2):
                    self.weight(self.next,h,half,codes,a,True,bubble=p%2)
                    self.next += 2+p%2
                    self.weight(self.next,h,half,codes,a,False)
                    self.next+=2
                sums[16*h:16*h+16] = [2*a*v for v in codes]
            self.next+=3
            self.read(sums)
        for p in range(256):
            for half in range(2):
                self.weight(self.next,0,half,codes,2**30,p==0)
                self.next+=2
        self.next+=3
        self.read([256*2**30*v for v in codes])
        # Correction-sensitive boundaries, tie signs, saturating positive
        # endpoint and random legal quotients.
        for den in [32768,32769,65536,170583,8388607,8388608]:
            d = 127*den
            for sign,q,offset in itertools.product([-1,1],[0,1,32767],[-1,0,1]):
                self.normalize(self.next,sign*(q*d+d//2+offset),d)
                self.next+=11
            for sign in [-1,1]:
                self.normalize(self.next,sign*(32768*d),d)
                self.next+=11
        for _ in range(192):
            d = 127*rng.randint(32768,8388608)
            self.normalize(self.next,rng.randint(-32768*d,32768*d),d)
            self.next+=11

    def load(self, queries):
        for h,q in enumerate(queries):
            for j in range(8):
                self.put(self.next,valid=1,op=0,slot=2*h+j//4,pair=j%4,query=packed(q[2*j:2*j+2],16))
                self.next+=1

    def dot(self, edge, h, k, q, bubble=0):
        result = sum(a*b for a,b in zip(q,k,strict=True))
        for half in range(2):
            self.put(edge+half*(1+bubble),valid=1,op=1,slot=2*h+half,
                     codes=packed(k[8*half:8*half+8],8))
        self.put(edge+5+bubble,dot=(1<<30) | (h<<28) | signed(result,28))
        return result

    def weight(self, edge, h, half, v, alpha, first, bubble=0, chained=False):
        for part in range(2):
            self.put(edge+part*(1+bubble),valid=1,op=2+part,slot=2*h+half,
                     codes=packed(v[8*half:8*half+8],8),alpha=alpha,first=int(first and part),
                     use_alpha=int(chained))

    def read(self, sums):
        for channel,v in enumerate(sums):
            self.put(self.next,read=1,channel=channel,sum=(1<<48) | signed(v,48))
            self.next+=1

    def replay(self, data):
        for a,b in data["M"]:
            self.product(self.next,a,b)
            self.next+=1
        self.load(data["Q"])
        peaks = [max(s for _,s in data["D"][h::4]) for h in range(4)]
        for i,(kpeak,*k) in enumerate(data["K"]):
            for h in range(4):
                t = self.next + 2*h
                dot = self.dot(t,h,k,data["Q"][h])
                score = clip((dot*kpeak*129+(1<<27))>>28)
                if (dot,score) != data["D"][4*i+h]:
                    raise AssertionError("decoder QK mismatch")
                self.product(t+6,dot,kpeak,use_dot=True)
                self.put(t+9,post=1,post_op=0,score_ref=(1<<16)|signed(score,16))
            self.next+=16
        sums = [0]*64
        mass = [0]*4
        for i,(vpeak,*v) in enumerate(data["V"]):
            for h in range(4):
                e,alpha = data["A"][4*i+h]
                if e*vpeak != alpha:
                    raise AssertionError("decoder alpha mismatch")
                mass[h]+=e
                delta = peaks[h]-data["D"][4*i+h][1]
                if self.exponent(self.next+h,delta,False,h,i==0) != e:
                    raise AssertionError("decoder exp mismatch")
                self.product(self.next+6+4*h,e,vpeak)
                self.put(self.next+6+4*h,use_weight=1,read_head=h)
                self.put(self.next+9+4*h,post=1,post_op=3)
                for half in range(2):
                    self.weight(self.next+9+4*h+2*half,h,half,v,alpha,i==0,chained=True)
                for j,code in enumerate(v):
                    sums[16*h+j] += alpha*code
            self.next+=28
        for j,v in enumerate(sums):
            d = mass[j//16]*127
            if (v,d,rounded(v,d)) != data["Y"][j]:
                raise AssertionError("decoder PV mismatch")
            self.put(self.next,read=1,channel=j,sum=(1<<48) | signed(v,48))
            self.normalize(self.next+1,v,d,use_sum=True)
            self.put(self.next+1,read_head=j//16)
            self.next+=11
        self.next+=1

    def write(self):
        flags = dict(reset=1,mult=1,valid=1,op=2,slot=3,pair=2,first=1,read=1,channel=6,
                     norm=1,use_sum=1,use_dot=1,post=1,post_op=2,post_head=2,read_head=2,
                     post_first=1,use_weight=1,use_alpha=1)
        fields = "query codes alpha a b raw divisor reciprocal product dot sum norm_ref score_ref mass_ref lut_ref".split()
        with Path("vectors.txt").open("w") as f:
            for t in range(max(self.commands)+2):
                row = self.commands[t]
                packed_flags = 0
                for name,n in flags.items():
                    packed_flags = (packed_flags<<n) | row.get(name,0)
                print(f"{packed_flags:x}",*(f"{row.get(k,0):x}" for k in fields),file=f)


if __name__ == "__main__":
    table(sys.argv[1] if len(sys.argv)==2 else None)
    stim = Stimulus()
    stim.probes()
    meta = {}
    if len(sys.argv)==2:
        data,meta["model"] = capture(sys.argv[1])
        stim.replay(data)
    meta.update(quotients=stim.normalizations, remainder_increments=stim.corrections)
    stim.write()
    Path("stimulus.json").write_text(json.dumps(meta,indent=2)+"\n")
