"""One table from every err_scale_*.json in a results directory (both developers' files).
  python experiments/geoprior_20261208/scale_table.py experiments/geoprior_20261208/results [more dirs]
Columns: MAE, error inside 11-deg cells, at 11-45, 45-90, 90 deg-image, range content (w1 of the image)."""
import sys, glob, json, os
print("| run | split | MAE | <11 | 11-45 | 45-90 | 90-img | range | 11-90 |\n|---|---|---|---|---|---|---|---|---|")
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "err_scale_*.json"))):
        j = json.load(open(f)); c = {k: v["w1"] for k, v in j["by_cell_px"].items()}
        v = [c["1x1"], c["1x1"] - c["16x16"], c["16x16"] - c["64x64"], c["64x64"] - c["128x128"],
             c["128x128"] - c["256x512"], c["256x512"], c["16x16"] - c["128x128"]]
        print(f"| {os.path.basename(j['run'])} | {j['split']} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
