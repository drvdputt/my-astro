import argparse
from astropy.io import fits

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--dump_header", action="store_true")
args = ap.parse_args()
for f in args.files:
    with fits.open(f) as hdu:
        hdu.info()
        if args.dump_header:
            for h in hdu:
                print(h.header)




