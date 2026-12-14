"""Round-trip the integer models. Unit tests use tiny synthetic sequences only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / 'results' / 'overnight'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def pack_stories(rows):
    return b''.join(struct.pack(f'<I{len(ids)}H', len(ids), *ids) for ids in rows)


def decode_pieces(rom):
    """Parse the byte decoder in the ROM, preserving pieces that split UTF-8."""
    data = rom.read_bytes()
    header = struct.unpack_from('<16H', data)
    size, vocab = header[13:15]
    raw = data[-size:]
    offsets = struct.unpack_from(f'<{vocab+1}H', raw)
    text = raw[2*(vocab+1):]
    return [text[i:j] for i, j in zip(offsets, offsets[1:])]


def source(tokens, pieces):
    """Recover original trimmed byte strings from the serialized token file."""
    start, result = 0, []
    while start < len(tokens):
        n, = struct.unpack_from('<I', tokens, start)
        start += 4
        ids = struct.unpack_from(f'<{n}H', tokens, start)
        start += 2*n
        if n < 2 or ids[0] or 0 in ids[1:]:
            raise ValueError('Bad story framing')
        result.append(b''.join(pieces[i] for i in ids[1:]))
    return result


def roundtrip(codec, rom, path, fsm=None, decoder=None):
    options = ['--fsm', fsm] if fsm else []
    tokens, archive, recovered = (path / f for f in ('tokens.bin', 'stories.nfc', 'recovered.bin'))
    masses, reverse = path / 'masses.bin', path / 'reverse.bin'
    encode = [codec, 'encode', rom, tokens, archive, '--masses', masses, *options]
    decode = [codec, 'decode', rom, archive, recovered, '--masses', reverse, *options]
    report = json.loads(subprocess.check_output(encode))
    readback = json.loads(subprocess.check_output(decode))
    if (tokens.read_bytes() != recovered.read_bytes() or
            masses.read_bytes() != reverse.read_bytes() or
            any(report.get(k) != v for k, v in readback.items())):
        raise ValueError('Lossless decode or mass replay failed')
    if (report['frame_bytes'] + report['payload_bytes'] != archive.stat().st_size or
            report['payload_bytes'] != (report['payload_bits'] + 7)//8 or
            report['targets']*8 != masses.stat().st_size):
        raise ValueError('Inconsistent file sizes')
    if decoder is not None and fsm is None:
        original = path / 'original.bin'
        subprocess.run([decoder, rom, tokens, original], check=True, stdout=subprocess.DEVNULL)
        reference = b''.join(struct.pack('<Q', r[2]) for r in struct.iter_unpack('<QQQ', original.read_bytes()))
        if masses.read_bytes() != reference:
            raise ValueError('Original C++ selected masses disagree')
        report['matching_fixed_masses'] = report['targets']
    else:
        report['matching_fixed_masses'] = None
    ideal = math.fsum(62-math.log2(m) for m, in struct.iter_unpack('<Q', masses.read_bytes()))
    if not math.isclose(ideal, report['ideal_bits'], rel_tol=1e-12):
        raise ValueError('Log loss mismatch')
    return report


def summarize(rom, stories, path, report, fsm=None):
    pieces = decode_pieces(rom)
    raw = (path / 'tokens.bin').read_bytes()
    decoded = (path / 'recovered.bin').read_bytes()
    texts = source(raw, pieces)
    if texts != source(decoded, pieces):
        raise ValueError('Unpacked source byte mismatch')
    docs = [json.loads(line) for line in stories.read_text().splitlines()]
    if (len(docs) != report['stories'] or raw != pack_stories(r['ids'] for r in docs)
            or any(len(b) != r['bytes'] or len(b.decode('utf-8')) != r['chars']
                   for b, r in zip(texts, docs, strict=True))):
        raise ValueError('Wrong corpus or decoder')
    chars = sum(r['chars'] for r in docs)
    size = sum(map(len, texts))
    nbytes = (path / 'stories.nfc').stat().st_size
    with (path / 'stories.nfc').open('rb') as f:
        magic = f.read(4).decode('ascii')
    if magic not in ('NFC1', 'NFK1', 'NFK4'):
        raise ValueError('Unknown cache mode')
    return dict(report, format=magic, kv_bits={'NFC1':8, 'NFK1':6, 'NFK4':4}[magic],
                fixed_sha256=digest(rom), fsm_sha256=digest(fsm) if fsm else None,
                split_sha256=digest(stories), stream_sha256=hashlib.sha256(raw).hexdigest(),
                archive_sha256=digest(path / 'stories.nfc'), selected_masses_sha256=digest(path / 'masses.bin'),
                chars=chars, bytes=size, archive_bytes=nbytes, roundtrip=True,
                ideal_bpc=report['ideal_bits']/chars, payload_bpc=8*report['payload_bytes']/chars,
                frame_bpc=8*report['frame_bytes']/chars, archive_bpc=8*nbytes/chars,
                archive_bpb=8*nbytes/size, padding_bits=8*report['payload_bytes']-report['payload_bits'],
                accounting='External shared model. Framing covers story boundaries, fingerprints and version. '
                           'Payload includes termination and padding. Trimmed stories only.')


def measure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', action='store_true', required=True)
    for name in ('rom', 'stories', 'codec', 'decoder', 'fsm', 'out'):
        parser.add_argument('--'+name, type=Path, required=name not in ('decoder', 'fsm'))
    args = parser.parse_args()
    if (args.decoder is None) == (args.fsm is None):
        parser.error('Specify one of --decoder for mass parity or --fsm for a corrected branch')
    args.out.mkdir(parents=True, exist_ok=False)
    data = [json.loads(line)['ids'] for line in args.stories.read_text().splitlines()]
    (args.out / 'tokens.bin').write_bytes(pack_stories(data))
    report = roundtrip(args.codec, args.rom, args.out, args.fsm, args.decoder)
    result = summarize(args.rom, args.stories, args.out, report, args.fsm)
    result.update(codec_sha256=digest(args.codec), decoder_sha256=digest(args.decoder) if args.decoder else None,
                  codec_source_sha256=digest(HERE / 'codec.cpp'), model_source_sha256=digest(ROOT/'fixed/decoder.cpp'),
                  correction=None)
    if args.fsm:
        data = args.fsm.read_bytes()
        if len(data) == 4096:
            result['correction'] = 'counts'
        elif data.startswith(b'ROL1'):
            result.update(correction='ROL1', fsm_source_sha256=digest(HERE/'role_net.hpp'))
        elif data.startswith(b'MEM1'):
            result.update(correction='MEM1', fsm_source_sha256=digest(HERE/'memory.hpp'))
        elif data.startswith(b'GAT1'):
            result.update(correction='GAT1', fsm_source_sha256=digest(HERE/'gate.hpp'))
        elif data.startswith(b'FST1'):
            result.update(correction='FST1', fsm_source_sha256=digest(HERE/'faststate.hpp'))
        else:
            result.update(correction='NFS1', fsm_source_sha256=digest(HERE/'fsm.hpp'))
    if result['kv_bits']!=8:
        result['kv_source_sha256'] = digest(HERE/'kv.hpp')
    (args.out / 'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


@unittest.skipUnless(shutil.which('g++'), 'Needs g++')
class Codec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.codec = cls.dir / 'codec'
        cls.reference = cls.dir / 'original'
        flags = ['g++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror']
        subprocess.run([*flags, '-DNF_CODEC_FSM', '-DNF_CODEC_FASTSTATE', HERE/'codec.cpp', '-o', cls.codec], check=True)
        subprocess.run([*flags, ROOT/'fixed/decoder.cpp', '-o', cls.reference], check=True)
        cls.rom = FROZEN / 'primary/fixed.bin'

    def test_boundaries_and_copies(self):
        rng = random.Random(27)
        ids = [[0, 2047], [0, 1, 2, 3, 2, 3, 2, 3, 2], [0]+[14, 798, 14, 798, 580]*30,
               [0]+[rng.randint(1, 2047) for _ in range(71)]]
        (self.dir/'tokens.bin').write_bytes(pack_stories(ids))
        for kind in ('primary', 'economy'):
            result = roundtrip(self.codec, FROZEN/kind/'fixed.bin', self.dir, decoder=self.reference)
            self.assertEqual(result['matching_fixed_masses'], sum(len(s)-1 for s in ids))
            self.assertEqual(result['frame_bytes'], 32 + 2*len(ids))
            self.assertLess(abs(result['payload_bits']-result['ideal_bits']), 2.01)

    def test_uniform_and_fsm(self):
        blob = bytearray(self.rom.read_bytes())
        _, w, *fields = struct.unpack_from('<16H', blob)
        vocab = fields[12]
        blob[24:26] = b'\0\0'  # disable copy
        blob[32:32+w*vocab//2] = b'\x88'*(w*vocab//2)
        uniform = self.dir/'uniform.bin'
        uniform.write_bytes(blob)
        targets = [[0, 1, 2, 3, 4, 2047, 1], [0, 1]]
        (self.dir/'tokens.bin').write_bytes(pack_stories(targets))
        result = roundtrip(self.codec, uniform, self.dir, decoder=self.reference)
        self.assertEqual(result['ideal_bits'], 77)
        fsm = self.dir/'branch.fsm'
        # All writes select +1. Only token 1 receives positive readout weights.
        commands = bytes([255])*(vocab*2)
        readout = bytes([0, 0, 255, 255])+bytes(2*vocab-4)
        header = struct.pack('<4s6H8h', b'NFS1', 0, vocab, 8, 9, 0, 0, *([16]*8))
        fsm.write_bytes(header+commands+readout)
        changed = roundtrip(self.codec, uniform, self.dir, fsm=fsm)
        self.assertLess(changed['ideal_bits'], 77)
        self.assertIsNone(changed['matching_fixed_masses'])
        self.assert_bad(['decode',uniform,self.dir/'stories.nfc'], b'model mismatch')

    def test_counts_and_faststate(self):
        # Uniform backbone. Counts gives token 1 a positive slope, all other
        # tokens get zero correction. Check growth, plateaus and story reset.
        blob = bytearray(self.rom.read_bytes())
        _, width, _, _, _, context = struct.unpack_from('<6H', blob)
        blob[24:26] = bytes(2)
        blob[32:32+width*1024] = bytes([0x88])*(width*1024)
        uniform = self.dir/'uniform.bin'
        uniform.write_bytes(blob)
        (self.dir/'tokens.bin').write_bytes(pack_stories([[0]+[1]*258, [0,1,1]]))
        image = self.dir/'counts.bin'
        params = bytearray(4096)
        params[2048+1] = 48
        image.write_bytes(params)
        roundtrip(self.codec, uniform, self.dir, fsm=image)
        mass = [v for v, in struct.iter_unpack('<Q', (self.dir/'masses.bin').read_bytes())]
        self.assertEqual(mass[0], 2**51)
        self.assertEqual(mass[:2], mass[-2:])
        for n in range(1, 258):
            if n+1 in (2,4,8,16,32,64,128,256):
                self.assertGreater(mass[n], mass[n-1])
            else:
                self.assertEqual(mass[n], mass[n-1])
        # FST1 bias −0.75 at token 1 uses Q6 and constant zero LUT.
        (self.dir/'tokens.bin').write_bytes(pack_stories([[0,1,1,1]]))
        body = bytearray(4096 + 1024)
        body[2] = (-48) & 255
        def fast(window):
            return struct.pack('<4s6H',b'FST1',0,2048,384,window,32,9)+body
        image.write_bytes(fast(context))
        result = roundtrip(self.codec, uniform, self.dir, fsm=image)
        self.assertGreater(result['ideal_bits'], 33)
        image.write_bytes(fast(context+1))
        result = subprocess.run([self.codec, 'encode', uniform, self.dir/'tokens.bin',
                                 self.dir/'bad.nfc', '--fsm', image],capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'window mismatch', result.stderr)

    def assert_bad(self, args, diagnostic):
        result = subprocess.run([self.codec, *args, self.dir/'invalid.bin'], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(diagnostic, result.stderr)

    def test_corruption_and_tokens(self):
        tokens = self.dir/'tokens.bin'
        archive = self.dir/'stories.nfc'
        tokens.write_bytes(pack_stories([[0, 31, 42]]))
        roundtrip(self.codec, self.rom, self.dir)
        frame = archive.read_bytes()
        self.assert_bad(['decode', FROZEN/'economy/fixed.bin', archive], b'model mismatch')
        for bad in (frame[:-1], frame[:29]+bytes([frame[29]^1])+frame[30:]):
            archive.write_bytes(bad)
            self.assert_bad(['decode', self.rom, archive], b'invalid frame checksum')
        for ids in ([0, 2048], [0, 0], [3, 1], [0]):
            tokens.write_bytes(pack_stories([ids]))
            self.assert_bad(['encode', self.rom, tokens], b'')


if __name__ == '__main__':
    if '--report' in sys.argv:
        measure()
    else:
        unittest.main()
