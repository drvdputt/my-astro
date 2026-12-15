"""Tools that work on both regular spectra and cubes"""

from specutils import Spectrum
import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy.nddata import StdDevUncertainty

U_FLAMBDA = u.W / u.sr / u.m**2 / u.um


def spectrum_from_array(flux, spectral_axis, unc, spectral_axis_last=False):
    return Spectrum(
        flux=flux,
        spectral_axis=spectral_axis,
        uncertainty=StdDevUncertainty(unc),
        move_spectral_axis="last" if spectral_axis_last else None,
    )


def ensure_flambda(spec: Spectrum):
    """Convert spectrum to flambda compatible units

    If conversion happens, new units will be W sr-1 m-2 um-1
    """
    if spec.flux.unit.is_equivalent(U_FLAMBDA):
        return spec

    if spec.flux.ndim == 1:
        return spec.with_flux_unit(
            U_FLAMBDA, equivalencies=u.spectral_density(spec.spectral_axis)
        )

    # stupid hack because the broadcasting of new_flux_unit doesn't work
    # properly. I remember that the above didn't work because of a
    # broadcasting problem (even though the shapes are fine, it has to
    # do with the axis order). Do it like this instead for now.
    assert spec.flux.ndim == 3

    if spec.spectral_axis_index != spec.flux.ndim - 1:
        flambda = (
            spec.flux.swapaxes(spec.spectral_axis_index, 2)
            .to(
                U_FLAMBDA,
                equivalencies=u.spectral_density(spec.spectral_axis),
            )
            .swapaxes(0, spec.spectral_axis_index)
        )
    else:
        flambda = spec.flux.to(
            U_FLAMBDA, equivalencies=u.spectral_density(spec.spectral_axis)
        )

    return Spectrum(
        flux=flambda, spectral_axis=spec.spectral_axis, wcs=spec.wcs, meta=spec.meta
    )


def raise_error_1d_only(s):
    if s.flux.ndim > 1:
        raise NotImplementedError("Spectral cubes are not supported here")


def raise_error_spectral_axis_not_last(s):
    if s.spectral_axis_index != s.flux.ndim - 1:
        raise NotImplementedError("Only Spectrum with spectral axis last is supported")


def mask_wavelength_range(s1d, wmin, wmax):
    return np.logical_and(wmin < s1d.spectral_axis, s1d.spectral_axis < wmax)


def slice_spectral_axis(s1d, mask):
    """Arbitrary slice of spectral axis using boolean mask

    Remove data points from a Spectrum object according to the given
    wavelength mask.

    Parameters
    ----------
    spec: Spectrum

    mask: bool array same size as spec wavelength axis
        True means to keep the data for that wavelength

    Returns
    -------

    Spectrum object with sliced flux, spectral axis, uncertainty, and a copy of the original metadata.

    """
    s1d_new = Spectrum(
        s1d.flux.take(mask, axis=s1d.spectral_axis_index),
        s1d.spectral_axis[mask],
        uncertainty=(
            None
            if s1d.uncertainty is None
            else s1d.uncertainty.take(mask, axis=s1d.spectral_axis_index)
        ),
    )
    s1d_new.meta = s1d.meta
    return s1d_new


def in_wavelength_ranges_mask(w, wmin_wmax_pairs):
    """
    Create mask indicating all wavelengths that in any of the given wavelength ranges

    Parameters
    ----------

    wmin_wmax_pairs : anything compatible with Nx2 array of floats
      E.g, in tuples: ((wmin, wmax), ...)
    """

    in_range_p = np.full(len(w), False)
    for wmin, wmax in wmin_wmax_pairs:
        in_range_p = in_range_p | np.logical_and(wmin < w, w < wmax)
    return in_range_p


def remove_wavelength_ranges(s1d, wmin_wmax_pairs):
    """Remove a list of wavelength ranges from a Spectrum.

    This is a common task applied before fitting a spectrum.

    Parameters
    ----------

    s1d: Spectrum

    wmin_wmax_pairs: list of (float, float)
        Every wavelength range (in micron) that needs to be removed.

    """
    to_remove = in_wavelength_ranges_mask(s1d.spectral_axis.value, wmin_wmax_pairs)
    print(f"Removing {np.count_nonzero(to_remove)} wavelength points")
    return slice_spectral_axis(s1d, ~to_remove)


def coadd(s1ds, new_spectral_axis=None):
    """Co-add any list of Spectrum objects.

    In the wavelength directions, all wavelength grids are considered to
    generate a suitable combined grid. All spectra are then interpolated
    on this grid and summed.

    Simple option to implement the grid: consider the average wavelength
    spacing of each grid and take the finest one. "Smarter" option: set
    up some sort of spectral point density curve, and use that to
    generate a variable grid spacing.

    But in regions where only one spectrum is provided, or where grids
    are (near) identical, the generated points should be as close as
    possible to the original...

    If cubes, they need to have the same spatial shapes (not supported
    for now)

    Parameters
    ----------

    s1ds: list of Spectrum

    new_spectral_axis: new wavelength grid. In the future, I want this
    to be somewhat automatic if None is chosen.

    """
    pass


def take_s1d_or_quantities(func):
    """
    Decorate function so that it can take either s1d or (wavelength, flux, uncertainty).
    """

    def decorated_func(
        *args, s1d=None, wavelength=None, flux=None, uncertainty=None, **kwargs
    ):
        if s1d is not None:
            w = s1d.spectral_axis
            f = s1d.flux
            u = s1d.uncertainty
        else:
            w = wavelength
            f = flux
            u = uncertainty

        return func(*args, wavelength=w, flux=f, uncertainty=u, **kwargs)

    return decorated_func


@take_s1d_or_quantities
def write_ascii_etc(fn, wavelength, flux, uncertainty):
    """Write a spectrum1d in ascii compatible with HST ETCs

    args: fn (str): filename
    """
    flux_etc = flux.to(u.erg * u.cm**-2 * u.s**-1 * u.angstrom**-1).value
    wavelength_etc = wavelength.to(u.angstrom).value
    good = (flux_etc > 0) & (wavelength_etc > 0) & np.isfinite(flux_etc)
    np.savetxt(fn, np.column_stack((wavelength_etc[good], flux_etc[good])))


@take_s1d_or_quantities
def write_ecsv(fn, wavelength, flux, uncertainty, **kwargs):
    """Write spectrum (in astropy quantities) to ecsv file

    s1d: Spectrum
        If not given, then the individual wavelength, flux, uncertainty
        arguments should be used.

    wavelength: Quantity

    flux: Quantity

    uncertainty: array like or e.g. StdDevUncertainty
        (will be converted to array and multiplied with flux unit)

    fn: str
        file name, best is to use ECSV

    kwargs: arguments passed through to write() function of
        astropy.table.Table.

    """
    t = Table()
    t.add_column(wavelength, name="wavelength")
    t.add_column(flux, name="flux")
    if uncertainty is not None:
        t.add_column(uncertainty.array * flux.unit, name="uncertainty")
    t.write(fn, **kwargs)


def read_ecsv(fn):
    t = Table.read(fn)
    return Spectrum(
        t["flux"].quantity,
        t["wavelength"].quantity,
        uncertainty=(
            StdDevUncertainty(t["uncertainty"]) if "uncertainty" in t.colnames else None
        ),
    )


def normalize(w, flux, wnorm, wnorm_bottom=None, ax=None):
    """
    Normalize by amplitude and shift spectrum

    wnorm: float or 2-tuple of float
        Wavelength at which flux will be chosen for normalization. When tuple:
        range in which the maximum flux is used instead.

    wnorm_bottom: float
        Wavelength at which the flux will be used as the offset.
        Fmax - amplitude is the normalization factor. The spectrum is shifted
        down by offset before normalization.

    ax: if given, plot the points used for normalization (unimplemented)

    Returns
    -------
    dict: {'flux': normalized flux
            'inorm': index of 'top' data point used to normalize
            'inorm_bottom': index of 'bottom data point}

    """
    # as normalization factor, choose amplitude of feature at wnorm?
    # I.e. the difference between 16.4 flux and continuum?

    if wnorm_bottom is None:
        inorm_bottom = None
        offset = np.percentile(flux, 1)
    else:
        inorm_bottom = np.searchsorted(w, wnorm_bottom)
        offset = flux[inorm_bottom]

    if hasattr(wnorm, "__len__"):
        istart = np.searchsorted(w, wnorm[0])
        istop = np.searchsorted(w, wnorm[1])
        inorm = np.argmax(flux[istart:istop]) + istart
    else:
        inorm = np.searchsorted(w, wnorm)
    fnorm = flux[inorm]

    factor = fnorm - offset

    # probably better to have some sort of continuum subtraction option,
    # so that we can compare the amplitudes of the features.
    return {
        "flux": (flux - offset) / factor,
        "inorm": inorm,
        "inorm_bottom": inorm_bottom,
    }
