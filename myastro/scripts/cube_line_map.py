import numpy as np
from matplotlib import pyplot as plt
from specutils import Spectrum
from argparse import ArgumentParser
from astropy.wcs import WCS
from astropy.io import fits
from astropy.io.registry.base import IORegistryError

from myastro.measure_lines import cube_line_map
from myastro import load
from myastro import spectrum_general

ap = ArgumentParser()
ap.add_argument(
    "-w",
    "--wavelength",
    type=float,
    required=True,
    help="wavelength of emission line of interest in µm",
)
ap.add_argument("-i", "--input", required=True, help="input cube file (s3d.fits")
ap.add_argument("-o", "--output", help="output map file (fits)", default=None)
ap.add_argument("-p", "--plot", help="show plot of map", action="store_true")
args = ap.parse_args()

try:
    s3d = Spectrum.read(args.input)
    s3d.wcs = WCS(s3d.meta["header"])
except IORegistryError:
    s3d = load.custom_cube_spectrum(args.input)

s3d = spectrum_general.ensure_flambda(s3d)

map = cube_line_map(s3d, args.wavelength)

if args.output is not None:
    header = s3d.wcs.celestial.to_header()
    hdu = fits.PrimaryHDU(map, header=header)
    hdu.writeto(args.output, overwrite=True)

if args.plot:
    fig, ax = plt.subplots(layout="constrained")
    imshow = ax.imshow(map.T, vmin=0, vmax=np.nanpercentile(map, 90), origin="lower")
    fig.colorbar(imshow, ax=ax)
    plt.show()
