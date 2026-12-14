"""Prepare SRAM inputs, oracle responses and optional D82 dev-only traces."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

DEV = "0c309dd83564ef88b8f7bd9b1cf2429fe7f4a8d385597474f9377e4a808197b4"
BLOCK = struct.Struct("<1024I")
TB_BLOCK = struct.Struct(">1024I")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def synthetic(kind):
    header = struct.pack("<4s6H",b"FST1",kind,2048,384,140,32,9)
    # Exercise both limits, including sums wider than 17 bits.
    coeffs = bytes((x & 255) for i in range(2048) for x in (i*31+127, i*59-128))
    table = [32767,-32768,0,-1,-8192,1536,2047,32766]
    lut = [table[(i+7*(i//16))%8] if i<128 else ((127*i+73)&65535)-32768 for i in range(512)]
    rom = header+coeffs+struct.pack("<512h",*lut)
    tokens = [0,2047,2047,2047,2047,5,6,7,5,6,4,0,1,2,3,4,5,6,7,8,9,1,2,1,2,1,2,3,4,5,6,7]
    logits = []
    for i in range(len(tokens)):
        values = [32767, -32768, 0, 32000, -32000, -1, 1]
        x = [values[(j+i)%7] if j<128 else ((j*1031+i*773)&65535)-32768 for j in range(2048)]
        x[0],x[16] = 32767,-32768
        logits.append(struct.pack("<2048h",*x))
    return rom,tokens,logits


def development(exe, path, dev, folder):
    data = dev.read_bytes()
    if digest(data)!=DEV:
        raise ValueError("Only the pinned development file is supported")
    ids = json.loads(data.splitlines()[5])["ids"]
    if len(ids)<=385 or ids[0]!=0 or min(ids[1:])<=0:
        raise ValueError("Expected a full development story spanning a wrap")
    rom = path.read_bytes()
    header = struct.unpack_from("<16H",rom)
    if header[0]!=0x3146 or header[14]!=2048:
        raise ValueError("Expected the integer D82 decoder image")
    src, dst, trace = [folder/p for p in ("tokens.bin","masses.bin","trace.bin")]
    src.write_bytes(struct.pack("<I",len(ids))+struct.pack(f"<{len(ids)}H",*ids))
    subprocess.run([exe,path,src,dst,trace],check=True,stdout=subprocess.PIPE)
    raw = trace.read_bytes()
    n = 36*header[4]+4096
    if len(raw)!=(len(ids)-1)*n:
        raise ValueError("Wrong KV8 trace size")
    inputs = [raw[i-4096:i] for i in range(n,len(raw)+1,n)]
    return ids[:-1],inputs,header[5],digest(rom)


def emit(oracle, folder, rom, tokens, inputs, extra):
    folder.mkdir(exist_ok=True)
    raw = folder/"image.bin"
    raw.write_bytes(rom)
    words = struct.unpack("<1284I",rom)
    (folder/"rom.hex").write_text("".join(f"{w:08x}\n" for w in words))
    pairs = list(zip(tokens,inputs,strict=True))
    stream = b"".join(struct.pack("<H",token)+x for token,x in pairs)
    out = subprocess.check_output([oracle,raw],input=stream)
    if len(out)!=4096*len(tokens):
        raise ValueError("Incomplete oracle output")
    vectors = folder/"vectors.dat"
    with vectors.open("wb") as dest:
        for i,(token,x) in enumerate(pairs):
            dest.write(struct.pack(">I",token))
            dest.write(TB_BLOCK.pack(*BLOCK.unpack(x)))
            dest.write(TB_BLOCK.pack(*BLOCK.unpack_from(out,i*4096)))
    meta = dict(**extra,steps=len(tokens),rom_sha256=digest(rom),inputs_sha256=digest(stream),
                answers_sha256=digest(out),vectors_sha256=digest(vectors.read_bytes()))
    (folder/"vectors.json").write_text(json.dumps(meta,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls",type=Path)
    parser.add_argument("--dev",type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    for i,name in enumerate(["agecopy","agecount"]):
        emit(root/"oracle",root/name,*synthetic(i),dict(variant=name,source="synthetic"))
    if bool(args.controls)!=bool(args.dev):
        parser.error("Supply both --controls and --dev for development replay")
    if args.controls:
        tokens,inputs,context,model = development(root/"decoder",args.controls/"d4"/"fixed.bin",args.dev,root)
        for i,name in enumerate(["d4","d5"]):
            rom = (args.controls/name/"side.bin").read_bytes()
            if struct.unpack_from("<4s6H",rom)!=(b"FST1",i,2048,384,context,32,9):
                raise ValueError("Wrong variant or backbone context")
            emit(root/"oracle",root/name,rom,tokens,inputs,
                 dict(source="dev",variant=["agecopy","agecount"][i],backbone_sha256=model,
                      dev_sha256=DEV,story=5))


if __name__ == "__main__":
    main()
