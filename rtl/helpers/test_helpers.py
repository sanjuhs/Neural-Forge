"""Width checks and consistency checks for the pinned mapped replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import unittest

from rtl.helpers.fanout import buffer_netlist

HERE = Path(__file__).resolve().parent


class HelperTest(unittest.TestCase):
    def test_alpha_limbs(self):
        for high in (0,1,16383,16384):
            for lo in range(65536 if high != 16384 else 1):
                alpha = (high<<16) + lo
                signed = lo if lo < 32768 else lo-65536
                carry = lo >> 15
                self.assertEqual(alpha,signed+((high+carry)<<16))
                self.assertLess(high+carry,32768)

    def test_corrected_quotient(self):
        rng = random.Random(731)
        for den in [32768,32769,8388607,8388608]+[rng.randrange(32768,8388609) for _ in range(1000)]:
            d = 127*den
            inv = (1<<46)//d
            self.assertLess(d,1<<30)
            self.assertLess(inv,1<<25)
            for v in (32768*d,-32768*d,d//2,-(d//2),rng.randint(-32768*d,32768*d)):
                n = abs(v)+(d-int(v<0))//2
                self.assertLess(n,1<<46)
                x,u = divmod(n,1<<17)
                y,t = divmod(inv,1<<17)
                acc = ((u*t)>>17) + u*y + x*t + ((x*y)<<17)
                q = acc >> 29
                self.assertLess(q,1<<16)
                q += n>=d and q*d<=n-d
                self.assertEqual(-q if v<0 else q,(v+d//2)//d)

    def test_drive_tree(self):
        # A shared enable drives 384 bits in one attention half.
        cells = {str(i):dict(port_directions={"CLK":"input","DE":"input","Q":"output"},
                             connections={"CLK":[2],"DE":[3],"Q":[i+10]}) for i in range(384)}
        net = {"modules":{"dut":{"ports":{"clk":{"bits":[2]}},"cells":cells}}}
        self.assertEqual(buffer_netlist(net,"dut"),54)
        loads = Counter()
        parents = {}
        for key,cell in cells.items():
            links = cell["connections"]
            if key.startswith("nf_buf_"):
                parents[links["X"][0]] = links["A"][0]
                loads.update(links["A"])
            else:
                self.assertEqual(links["CLK"],[2])
                loads.update(links["DE"])
        self.assertLessEqual(max(loads.values()),8)
        for i in range(384):
            source = cells[str(i)]["connections"]["DE"][0]
            self.assertEqual(parents[parents[source]],3)

    def test_replay_sources(self):
        receipt = json.loads((HERE/"evidence.json").read_text())
        projection = json.loads((HERE.parent/"evidence.json").read_text())
        margin = json.loads((HERE/"margin.json").read_text())
        digest = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
        self.assertEqual(margin["helper_receipt_sha256"],digest(HERE/"evidence.json"))
        self.assertEqual(margin["margin_source_sha256"],digest(HERE/"margin.py"))
        self.assertEqual(margin["projection_receipt_sha256"],digest(HERE.parent/"evidence.json"))
        self.assertEqual(margin["rom_sha256"],receipt["stimulus"]["model"]["rom_sha256"])
        self.assertEqual(projection["lib_sha256"],receipt["liberty_sha256"])
        for file,want in receipt["source_sha256"].items():
            self.assertEqual(digest(HERE/file),want)
        units = receipt["units"]
        area = sum(units[k]["area_um2"] for k in ("nf_helper","nf_attention","nf_attention_post"))
        for row in margin["schedules"]:
            engines = row["engines"]
            expected = (area+engines*projection["cell_area_um2"])/1e6
            self.assertAlmostEqual(expected,row["mapped_subset_mm2"],places=8)
            self.assertEqual(row["with_drains"]-row["base"],
                             9*margin["projection_slabs"]+margin["head_tiles"])


if __name__ == "__main__":
    unittest.main()
