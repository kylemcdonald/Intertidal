"""Compare recorded runs: python3 tools/compare.py <reference> <second reference> <candidate>... [--sheet out.png]

Breaking waves are chaotic, so two runs of the same program differ. The second reference run shows by how much. A
candidate is as good as the original when its numbers are close to those of that run (all numbers are relative to the
first reference).

  px, px4, px16   RMS difference of the pictures (0..255): sharp, and blurred by 4 and 16 pixels
  hist            distance between brightness histograms, in grey levels (earth mover's distance)
  detail          fine detail relative to the reference: energy of the picture above ~8 pixels wavelength
  height          RMS difference of the water surface in mm
  foam            RMS difference of the foam map after blurring over 3 cm, in layers; cover: share of area with foam
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def load(folder):
    run = json.load(open(f"{folder}/run.json"))
    meta = run["meta"]
    w, h = meta["size"]
    nx, ny, _ = meta["grid"]
    fx, fy = meta["foamMap"]
    shots = {}
    for entry in run["series"]:
        if "drops" not in entry:
            continue
        t = round(entry["time"])
        raw = np.fromfile(f"{folder}/{t}.bgra", np.uint8).reshape(h, meta["row"])[:, : w * 4].reshape(h, w, 4)
        rgb = raw[..., 2::-1] if meta["format"].startswith("bgra") else raw[..., :3]
        shots[t] = (
            rgb.astype(np.float32),
            np.fromfile(f"{folder}/{t}.height", np.float32).reshape(ny, nx),
            np.fromfile(f"{folder}/{t}.foam", np.float32)[: fx * fy].reshape(fy, fx),
        )
    return run["series"], shots


def rms(a):
    return float(np.sqrt(np.mean(a**2)))


def detail(rgb):
    grey = rgb.mean(-1)
    return rms(grey - gaussian_filter(grey, 1.5))


def main():
    args = sys.argv[1:]
    sheet = None
    if "--sheet" in args:
        i = args.index("--sheet")
        sheet = args[i + 1]
        del args[i : i + 2]
    runs = {name.rstrip("/").split("/")[-1]: load(name) for name in args}
    names = list(runs)
    ref_series, ref = runs[names[0]]
    print(f"{'run':<14}{'px':>7}{'px4':>7}{'px16':>7}{'hist':>7}{'detail':>8}{'height':>8}{'foam':>7}{'cover':>7}")
    for name in names:
        _, shots = runs[name]
        rows = []
        for t in sorted(set(ref) & set(shots)):
            (p, z, f), (p0, z0, f0) = shots[t], ref[t]
            blur = lambda a, s: gaussian_filter(a, (s, s, 0))
            hist = np.abs(np.sort(p.mean(-1), None) - np.sort(p0.mean(-1), None)).mean()
            if z.shape != z0.shape:
                z = np.asarray(Image.fromarray(z).resize(z0.shape[::-1], Image.BILINEAR))
            rows.append([
                rms(p - p0), rms(blur(p, 4) - blur(p0, 4)), rms(blur(p, 16) - blur(p0, 16)), hist,
                detail(p) / detail(p0), 1000 * rms(gaussian_filter(z, 1) - gaussian_filter(z0, 1)),
                rms(gaussian_filter(f, 5) - gaussian_filter(f0, 5)), (f > 0.1).mean() / max((f0 > 0.1).mean(), 1e-6),
            ])
        m = np.mean(rows, 0)
        print(f"{name:<14}{m[0]:7.2f}{m[1]:7.2f}{m[2]:7.2f}{m[3]:7.2f}{m[4]:8.3f}{m[5]:8.2f}{m[6]:7.3f}{m[7]:7.3f}")
    print("\nTotals, mean over the run, relative to the first reference")
    keys = ["volume", "energy", "surfaceEnergy", "spray", "foam", "bubbles", "mist"]
    print(f"{'run':<14}" + "".join(f"{k:>14}" for k in keys))
    mean = lambda series, k: np.mean([e[k] for e in series if e["time"] > 0.5])
    for name in names:
        s = runs[name][0]
        print(f"{name:<14}" + "".join(f"{mean(s, k) / mean(ref_series, k):14.3f}" for k in keys))
    if sheet:
        times = [t for t in (2, 4, 6, 8) if t in ref]
        scale = 0.5
        h, w = ref[times[0]][0].shape[:2]
        tw, th = int(w * scale), int(h * scale)
        out = Image.new("RGB", (tw * len(names), th * len(times)))
        for i, name in enumerate(names):
            for j, t in enumerate(times):
                if t in runs[name][1]:
                    tile = Image.fromarray(runs[name][1][t][0].astype(np.uint8)).resize((tw, th), Image.LANCZOS)
                    ImageDraw.Draw(tile).text((8, 6), f"{name}  {t} s", fill="white")
                    out.paste(tile, (i * tw, j * th))
        out.save(sheet)


main()
