#!/usr/bin/env bash
# Optional independent cell-corner check, using one nominal RC model throughout.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Use corners.sh BUILD_DIR after run.sh}"
stage=extract
mode=--corners
if test -s placed.def && ! test -s routed.spef; then
    stage=guide
    mode=--guide-corners
else
    test -s routed.spef
fi
mkdir corners
cd corners
corners=(tt_025C_1v80 ss_100C_1v60 ff_n40C_1v76 ff_100C_1v95)
if [[ -n "${CORNER_CACHE:-}" ]]; then
    for corner in "${corners[@]}"; do
        cp "$CORNER_CACHE/sky130_fd_sc_hd__$corner.lib" .
    done
else
	python3 -c 'import dataclasses_json'
	root=7198cf647113f56041e02abf3eb623692820c5e1
	hd=ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1
	base=https://codeload.github.com/google
	curl -fsSL --retry 3 "$base/skywater-pdk/tar.gz/$root" -o pdk.tar.gz
	curl -fsSL --retry 3 "$base/skywater-pdk-libs-sky130_fd_sc_hd/tar.gz/$hd" -o hd.tar.gz
	sha256sum -c - <<-'HASHES'
	82fa372bd6a526821e8f031ddcd04eee24b68e7efc011d01dac4e91828389270  pdk.tar.gz
	c613384ff89ea065c0d91e31db223471d7d70e546f6972c3b96f2abb8e7a8faf  hd.tar.gz
	HASHES
	mkdir hd
	tar -xzf pdk.tar.gz --strip-components=3 --wildcards '*/scripts/python-skywater-pdk/skywater_pdk/*.py'
	tar -xzf hd.tar.gz -C hd --strip-components=1 --wildcards '*.lib.json'
	python3 -c 'from skywater_pdk.liberty import main; raise SystemExit(main())' hd "${corners[@]}" -o .
fi
sha256sum -c - <<'HASHES'
e064286ab5bbfe7bd6de13c4271205ee43305e56169387324da1c1e09f2fedde  sky130_fd_sc_hd__tt_025C_1v80.lib
5cf7ead9fe9eac51ce20618831f837e1904dbdb6f122d8f5805fa23275534eb2  sky130_fd_sc_hd__ss_100C_1v60.lib
695849c677149c576a083dd0d8e0d4e541d3a3efcc7b511bb8f94c462dbb15ad  sky130_fd_sc_hd__ff_n40C_1v76.lib
572ea1f10740515cd72ecb54bb97a38f92ab0a22cb831911faeb645c9da5fdb7  sky130_fd_sc_hd__ff_100C_1v95.lib
HASHES
for corner in "${corners[@]}"; do
    mkdir "$corner"
    (
        cd "$corner"
        cp ../../constraints.tcl .
        cp "../sky130_fd_sc_hd__$corner.lib" pvt.lib
        log=extract.log
        if [[ "$stage" == guide ]]; then log=timing.log; fi
        "${OPENROAD:-openroad}" -no_init -threads 1 -exit "$src/$stage.tcl" 2>&1 | tee "$log"
    )
done
cd ..
python3 "$src/evidence.py" "$mode"
