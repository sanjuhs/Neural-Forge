"""Collect a fixed-decoder arithmetic trace without a validation corpus."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import struct
import subprocess

CPP = Path(__file__).resolve().parents[2] / 'fixed/decoder.cpp'


def instrument(source):
    """Add probes to a disposable compilation. Fail if the decoder has changed."""
    def before(needle, line):
        nonlocal source
        if source.count(needle) != 1:
            raise RuntimeError(f"Review the decoder trace probe at {needle!r}")
        source = source.replace(needle, line+'\n'+needle)

    before("struct Matrix {", "bool probing = false;")
    before("auto* x=scratch.data();", "probing = pos == span;")
    before("return rs(i64{dot(row,x)}", r"""
        if (probing) std::cerr << "M " << dot(row,x) << ' ' << scales[row] << '\n';
    """)
    before("int seen=std::min(pos+1,span)", r"""
        bool watch = probing && ring==cache.data()+(layers-1)*span
                    && q==scratch.data()+q_offset;
        if (watch) {
            for (int a=0; a<count; ++a) {
                std::cerr << "Q";
                for(int j=0;j<D;++j) std::cerr << ' ' << q[D*a+j];
                std::cerr << '\n';
            }
            for (int i=0; i<span; ++i) {
                std::cerr << "K " << ring[i].key_peak;
                for(auto z:ring[i].k) std::cerr << ' ' << int(z);
                std::cerr << "\nV " << ring[i].value_peak;
                for(auto z:ring[i].v) std::cerr << ' ' << int(z);
                std::cerr << '\n';
            }
        }
    """)
    before("tmp[i*count+a]=i16(s);", r"""
        if (watch) std::cerr << "D " << dot << ' ' << s << '\n';
    """)
    before("for (int j=0; j<D; j++) sums", r"""
        if (watch) std::cerr << "A " << e << ' ' << alpha << '\n';
    """)
    before("y[a*D+j]=clamp", r"""
        if (watch) std::cerr << "Y " << v << ' ' << divisor << ' '
                             << std::clamp<i64>(v<0 ? -result : result,-32768,32767) << '\n';
    """)
    return source


def capture(rom):
    """Probe layer L-1, heads 0..3, just after the first KV wrap."""
    rom = Path(rom).resolve()
    blob = rom.read_bytes()
    magic,w,h,ff,layers,span,*_ = struct.unpack_from("<16H",blob)
    vocab, = struct.unpack_from("<H",blob,28)
    if magic != 0x3146 or h < 4 or span > 256 or vocab < 2:
        raise ValueError("A fixed decoder with a full four-head tile is required")
    ids = [0] + [1 + (37*j + 123) % (vocab-1) for j in range(span+1)]
    story = struct.pack(f"<I{len(ids)}H",len(ids),*ids)
    Path("synthetic.ids").write_bytes(story)
    source = CPP.read_text()
    for name, code in (("original",source),("probed",instrument(source))):
        subprocess.run(["g++","-std=c++20","-O3","-x","c++","-","-o",name],
                       input=code, text=True, check=True)
        run = subprocess.run(["./"+name,rom,"synthetic.ids",name+".masses"],
                             capture_output=True,text=True,check=True)
    masses = Path("original.masses").read_bytes()
    if masses != Path("probed.masses").read_bytes() or len(masses) != 24*(span+1):
        raise AssertionError("instrumented decoder changed the output")
    data = defaultdict(list)
    for line in run.stderr.splitlines():
        key,*numbers = line.split()
        data[key].append(tuple(map(int,numbers)))
    rows = vocab + layers*((h+2)*16 + w + ff + w)
    if {k:len(v) for k,v in data.items()} != dict(
            M=rows,Q=4,K=span,V=span,D=4*span,A=4*span,Y=64):
        raise AssertionError("trace shape mismatch")
    digest = lambda b: sha256(b).hexdigest()
    meta = dict(rom_sha256=digest(blob), decoder_sha256=digest(source.encode()),
                synthetic_ids_sha256=digest(story), masses_sha256=digest(masses),
                unchanged_mass_fields=3*(span+1), input_position=span, layer=layers-1,
                heads=[0,1,2,3], row_products=rows, qk_dots=4*span,
                pv_sums_and_quotients=64, signed_low_limb_carries=sum(
                    (a>>15)&1 for e,a in data["A"]))
    return data, meta
