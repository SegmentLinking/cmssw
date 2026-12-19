#!/usr/bin/env python3
"""Install a pixel link network exported by wp_pixel_link_DNN.py --export: copy the weights header to
src/alpaka/pT3NeuralNetworkWeights.h and replace the kWp_pT3 / kWp_pT5 tables (with their comments) in namespace pt3dnn
of interface/alpaka/Common.h. Then clang-format both files (pixel_link_DNN.md, section 3).
  python3 install_pixel_link_WP.py --weights WORK/export/pixel_link_pT3NeuralNetworkWeights.h \
      --table WORK/export/pixel_link_kWp.h"""

import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--table", required=True, help="<out>_kWp.h written by wp_pixel_link_DNN.py --export")
ap.add_argument("--common-h", default=os.path.join(HERE, "../../../interface/alpaka/Common.h"))
ap.add_argument("--weights-dst", default=os.path.join(HERE, "../../../src/alpaka/pT3NeuralNetworkWeights.h"))
a = ap.parse_args()
s = open(a.common_h).read()
i = s.index("namespace pt3dnn")
j = s.index("namespace", i + len("namespace pt3dnn"))  # end of the pt3dnn block (next namespace)
blk, n = re.subn(
    r"(      //[^\n]*\n)*      HOST_DEVICE_CONSTANT float kWp_pT3\[kPtBins\]\[kEtaBins\] = \{.*?\};\n"
    r"(      //[^\n]*\n)*      HOST_DEVICE_CONSTANT float kWp_pT5\[kPtBins\]\[kEtaBins\] = \{.*?\};\n",
    lambda m: open(a.table).read(),
    s[i:j],
    count=1,
    flags=re.S,
)
assert n == 1, "kWp_pT3 / kWp_pT5 not found in namespace pt3dnn"
open(a.common_h, "w").write(s[:i] + blk + s[j:])
shutil.copyfile(a.weights, a.weights_dst)
print("installed", a.weights, "and", a.table)
