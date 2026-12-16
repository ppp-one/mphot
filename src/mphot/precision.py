"""Photometric precision budget of an observation."""

import numpy as np
import pandas as pd
from scipy.integrate import simpson as simps

from mphot.constants import (
    AIRMASS_VALUES,
    GRID_FLUX_INGREDIENTS_NAME,
    PC,
    PWV_VALUES,
    VEGA_FILE,
    WAVELENGTHS,
)
from mphot.grid import generate_grids, interpolate_grid, load_grids
from mphot.paths import DATAFILES_DIR, grid_path
from mphot.psf import aperture_fraction, star_shape
from mphot.utils import gaussian, interpolate_dfs


def _peak_pixel_rate(
    fwhm: float,
    N_star: float,
    N_sky: float,
    N_dc: float,
    plate_scale: float,
    psf_peak: float | None = None,
) -> float:
    """
    Electron rate of the brightest pixel of the point spread function.

    Args:
        fwhm (float): Full width at half maximum of the point spread function.
        N_star (float): Number of star counts.
        N_sky (float): Number of sky counts.
        N_dc (float): Number of dark current counts.
        plate_scale (float): Plate scale in arcseconds per pixel.
        psf_peak (float, optional): Fraction of the star counts in the brightest pixel. If None, it comes from a Gaussian with this fwhm. Default is None.

    Returns:
        float: Electrons per second collected by the central pixel.
    """

    if psf_peak is not None:
        return N_star * psf_peak + (N_sky + N_dc)

    sigma_IR = (fwhm / plate_scale) / 2.355  # in pix

    x = np.linspace(-0.5, 0.5, 100)
    y = x

    return N_star * simps(y=gaussian(y, sigma_IR), x=y) * simps(
        y=gaussian(x, sigma_IR), x=x
    ) + (N_sky + N_dc)


def image_pixel(props: dict) -> tuple[int, float, float, float]:
    """
    Plate scale, dark current and read noise of one image pixel.

    The instrument properties are for one detector pixel. With
    "pixel_binning" k, one image pixel is k x k detector pixels, and their
    light and dark current add. In "digital" binning (CMOS), each detector
    pixel is read, so the read noise adds too. In "on-chip" binning (CCD), the
    charge is added before the readout, so there is one read noise. A camera
    that averages the binned values gives the same SNR as one that adds them,
    because the signal and the noise change by the same factor. mphot checks
    saturation per detector pixel. With on-chip binning, the added charge can
    also fill the output register of a CCD; mphot does not check this.

    Args:
        props (dict): Instrument properties with "plate_scale", "N_dc" and
            "N_rn" per detector pixel, and optionally "pixel_binning"
            (default 1) and "pixel_binning_type" ("digital", the default, or
            "on-chip").

    Returns:
        tuple: k, plate scale ["/pix], dark current [e/s] and read noise [e]
            of one image pixel.
    """

    k = props.get("pixel_binning", 1)
    kind = props.get("pixel_binning_type", "digital")
    if k != int(k) or k < 1:
        raise ValueError(f"pixel_binning must be a whole number from 1, got {k}.")
    if kind not in ("digital", "on-chip"):
        raise ValueError(
            f"pixel_binning_type must be 'digital' or 'on-chip', got {kind!r}."
        )
    k = int(k)
    read_noise = props["N_rn"] * k if kind == "digital" else props["N_rn"]
    return k, props["plate_scale"] * k, props["N_dc"] * k**2, read_noise


def integration_time(
    fwhm: float,
    N_star: float,
    N_sky: float,
    N_dc: float,
    plate_scale: float,
    well_depth: float,
    well_fill: float,
    psf_peak: float | None = None,
) -> float:
    """
    Calculate the integration time for a given set of parameters.

    Args:
        fwhm (float): Full width at half maximum of the point spread function.
        N_star (float): Number of star counts.
        N_sky (float): Number of sky counts.
        N_dc (float): Number of dark current counts.
        N_rn (float): Number of read noise counts.
        plate_scale (float): Plate scale in arcseconds per pixel.
        well_depth (float): Maximum well depth of the detector.
        well_fill (float): Fraction of the well depth to be filled.
        psf_peak (float, optional): Fraction of the star counts in the brightest pixel. If None, it comes from a Gaussian with this fwhm. Default is None.

    Returns:
        float: Calculated integration time.
    """

    return (well_depth * well_fill) / _peak_pixel_rate(
        fwhm, N_star, N_sky, N_dc, plate_scale, psf_peak
    )


def convert_airmass(airmass: float, h: float) -> float:
    """
    Convert airmass at the observatory to an equivalent airmass at Paranal Observatory, assuming an isothermal atmospheric model.

    Args:
        airmass (float): Airmass at the observatory.
        h (float): Altitude of the observatory in meters.

    Returns:
        float: The equivalent converted airmass at Paranal Observatory.

    Reference:
        https://acp.copernicus.org/articles/7/6047/2007/
    """

    return airmass * np.exp((2440 - h) / 8000)


def scintillation_noise(
    r: float,
    t: float,
    N_star: float,
    h: float = 2440,
    C: float = 1.56,
    airmass: float = 1.5,
) -> float:
    """
    Calculate the scintillation noise for a given set of parameters.

    Args:
        r (float): Aperture radius in meters.
        t (float): Exposure time in seconds.
        N_star (float): Number of stars.
        h (float): Altitude of the observatory in meters. Default is 2440 for Paranal Observatory.
        C (float): Empirical coefficient. Default is 1.56, optimized for the 20-cm NGTS telescopes at Paranal Observatory.
        airmass (float, optional): Airmass value. Default is 1.5.

    Returns:
        float: The calculated scintillation noise.

    Reference:
        https://academic.oup.com/mnras/article/509/4/6111/6442285
    """

    return (
        np.sqrt(
            1e-5
            * C**2
            * pow(2 * r, -4 / 3)
            * t**-1
            * airmass**3
            * np.exp(-2 * h / 8000)
        )
        * N_star
        * t
    )


def get_precision(
    props: dict,
    props_sky: dict,
    Teff: float,
    distance: float,
    binning: float = 10,
    override_grid: bool = False,
    N_sky: float | None = None,
    N_star: float | None = None,
    scn: float | None = None,
    h: float = 2440,
    C: float = 1.56,
    exp_time: float | None = None,
) -> dict:
    """
    Calculate the precision of astronomical observations based on various parameters.

    Args:
        props (dict):
            Dictionary containing properties of the instrument and observation.
            Expected keys:
            - "name": str, name of the instrument
            - "plate_scale": float, plate scale of one detector pixel
            - "N_dc": float, dark current of one detector pixel
            - "N_rn": float, read noise of one detector pixel
            - "well_depth": float, well depth of one detector pixel
            - "well_fill": float, well fill level
            - "read_time": float, readout time of the detector
            - "r0": float, inner radius for aperture
            - "r1": float, outer radius for aperture
            - "ap_rad": float, optional, aperture radius
            - "pixel_binning": int, optional, binning factor k for k x k
              detector pixels. Default is 1. See `image_pixel`.
            - "pixel_binning_type": str, optional, "digital" (default) or
              "on-chip"

        props_sky (dict):
            Dictionary containing properties of the sky.
            Expected keys:
            - "pwv": float, precipitable water vapor
            - "airmass": float, airmass of the observation
            - "seeing": float, full width at half maximum (FWHM) of the seeing
            - "sky_factor": float, optional, the sky brightness relative to
              the Paranal sky model, for example 5 at a light-polluted site.
              Default is 1.
            - "psf_peak": float, optional, the fraction of the light of the
              star in its brightest detector pixel. Default is the value for
              a Gaussian with this seeing.
            - "psf": 2D array, optional, an image of a star on the detector
              pixels, without sky. Its scale is not important, because mphot
              divides it by its sum. It gives the brightest pixel and the
              fraction of the light in the aperture. Make it wide enough to
              contain the faint wings, because light out of the array is not
              counted. Give "psf" or "psf_peak", not both.

            The star shape is for one value of the seeing. If "seeing"
            changes, change the star shape too. Without "psf", all the light
            of the star is in the aperture.

        Teff (float):
            Effective temperature of the star in Kelvin.

        distance (float):
            Distance to the star in parsecs.

        binning (float, optional):
            Binning time in minutes. Default is 10.

        override_grid (bool, optional):
            If True, override existing grid files. Default is False.

        N_sky (float, optional):
            Sky counts per detector pixel [e/s], calculated if None. Default is None.

        N_star (float, optional):
            Number of star counts, calculated if None. Default is None.

        scn (float, optional):
            Scintillation noise, calculated if None. Default is None.

        h (float, optional):
            Altitude of the observatory in meters. Default is 2440 for Paranal Observatory.

        C (float, optional):
            Empirical coefficient used in the calculation of scn. Default is 1.56, optimized for the 20-cm NGTS telescopes at Paranal Observatory.

        exp_time (float, optional):
            Exposure time in seconds, calculated if None. Default is None.

    Returns:
        tuple: A tuple containing:
            image_precision : dict
                Precision of the image
            binned_precision : dict
                Precision of the binned image
            components : dict
                Various components used in the calculation. Values per pixel
                are for one image pixel, except the well depth, the well fill
                and the peak pixel fraction, which are for one detector pixel.
                "N_star [e/s]" is all the light of the star, and "aperture
                fraction" is the part of it in the aperture.
    """

    props = props.copy()
    props_sky = props_sky.copy()

    name = props["name"]
    plate_scale = props["plate_scale"]
    N_dc = props["N_dc"]
    well_depth = props["well_depth"]
    well_fill = props["well_fill"]
    read_time = props["read_time"]

    min_exp = props.get("min_exp", 0)
    max_exp = props.get("max_exp", np.inf)

    r0 = props["r0"]
    r1 = props["r1"]

    pwv = props_sky["pwv"]
    airmass = props_sky["airmass"]
    fwhm = props_sky["seeing"]
    psf, psf_peak = star_shape(props_sky)

    airmass_paranal = convert_airmass(airmass, h)

    # Saturation is per detector pixel, the noise per image pixel.
    k, image_scale, N_dc_image, N_rn_image = image_pixel(props)

    ap = (
        3 * (fwhm / image_scale)
    )  ## approx pixel radius around target star ## changed on to 3* 2022/04/26 from 10/2.355*

    if "ap_rad" in props:
        ap = props["ap_rad"] * (fwhm / image_scale)

    if override_grid or not grid_path(name, "flux", "coords").is_file():
        generate_grids(name)

    coords, data_flux, data_radiance = load_grids(name)

    # get values from grids
    flux = interpolate_grid(coords, data_flux, pwv, airmass_paranal, Teff)
    radiance = interpolate_grid(coords, data_radiance, pwv, airmass_paranal, Teff)
    radiance *= props_sky.get("sky_factor", 1.0)

    # collecting area of telescope
    A = np.pi * (r0**2 - r1**2)

    if N_star is None:
        N_star = flux * A / ((distance * PC) ** 2)
    else:
        flux = N_star * ((distance * PC) ** 2) / A

    if N_sky is None:
        N_sky = radiance * A * plate_scale**2
    else:
        radiance = N_sky / (A * plate_scale**2)

    t = integration_time(
        fwhm,
        N_star,
        N_sky,
        N_dc,
        plate_scale,
        well_depth,
        well_fill,
        psf_peak,
    )

    if exp_time is not None or (t < min_exp or t > max_exp):
        if t < min_exp:
            t = min_exp
        elif t > max_exp:
            t = max_exp

        if exp_time is not None:
            t = exp_time

        well_fill_value = t * _peak_pixel_rate(
            fwhm, N_star, N_sky, N_dc, plate_scale, psf_peak
        )
        well_fill = well_fill_value / well_depth

    npix = np.pi * ap**2
    N_sky_image = N_sky * k**2

    # The aperture radius is in image pixels, the psf in detector pixels. Only
    # the light in the aperture counts for the noise. All of it counts for the
    # saturation above.
    in_aperture = 1.0 if psf is None else aperture_fraction(psf, ap * k)
    N_ap = N_star * in_aperture

    if scn is None:
        scn = scintillation_noise(
            r0, t, N_ap, h=h, C=C, airmass=airmass
        )  # use unconverted airmass here

    precision = np.sqrt(
        N_ap * t + scn**2 + npix * (N_sky_image * t + N_dc_image * t + N_rn_image**2)
    ) / (N_ap * t)

    precision_star = 1 / np.sqrt(N_ap * t)
    precision_scn = np.sqrt(scn**2) / (N_ap * t)
    precision_sky = np.sqrt(npix * (N_sky_image * t)) / (N_ap * t)
    precision_dc = np.sqrt(npix * (N_dc_image * t)) / (N_ap * t)
    precision_rn = np.sqrt(npix * (N_rn_image**2)) / (N_ap * t)

    image_precision = {
        "All": precision,
        "Star": precision_star,
        "Scintillation": precision_scn,
        "Sky": precision_sky,
        "Dark current": precision_dc,
        "Read noise": precision_rn,
    }

    nImages = (binning * 60) / (t + read_time)

    binned_precision = {
        "All": precision / np.sqrt(nImages),
        "Star": precision_star / np.sqrt(nImages),
        "Scintillation": precision_scn / np.sqrt(nImages),
        "Sky": precision_sky / np.sqrt(nImages),
        "Dark current": precision_dc / np.sqrt(nImages),
        "Read noise": precision_rn / np.sqrt(nImages),
    }

    components = {
        "name": name,
        "Teff [K]": Teff,
        "distance [pc]": distance,
        "N_star [e/s]": N_star,
        "star_flux [e/m2/s]": flux / ((distance * PC) ** 2),
        "scn [e_rms]": scn,  # not sure of units
        "pixels in aperture [pix]": npix,
        "ap_radius [pix]": ap,
        "N_sky [e/pix/s]": N_sky_image,
        "sky_radiance [e/m2/arcsec2/s]": radiance,
        "seeing [arcsec]": fwhm,
        "pwv [mm]": pwv,
        "airmass": airmass,  # unconverted airmass
        'plate_scale ["/pix]': image_scale,
        "pixel_binning": k,
        "N_dc [e/pix/s]": N_dc_image,
        "N_rn [e_rms/pix]": N_rn_image,  # not sure of units
        "A [m2]": A,
        "r0 [m]": r0,
        "r1 [m]": r1,
        "t [s]": t,
        "well_depth [e/pix]": well_depth,
        "peak well_fill": well_fill,  # peak pixel
        "peak pixel fraction": _peak_pixel_rate(
            fwhm, 1.0, 0.0, 0.0, plate_scale, psf_peak
        ),
        "aperture fraction": in_aperture,
        "binning [mins]": binning,
        "read_time [s]": read_time,
        "binned images": nImages,
        "altitude [m]": h,
    }

    return image_precision, binned_precision, components


def vega_mag(
    SRFile: str,
    props_sky: dict,
    N_star: float,
    sky_radiance: float,
    A: float,
) -> dict:
    """
    Calculate the Vega magnitude for a given spectral response file and sky properties.

    Args:
        SRFile (str):
            Path to the spectral response CSV file.
        props_sky (dict):
            Dictionary containing properties of the sky.
            Expected keys:
            - "pwv": float, precipitable water vapor
            - "airmass": float, airmass of the observation
        N_star (float):
            Number of star counts.
        sky_radiance (float):
            Sky radiance value.
        A (float):
            Aperture area in square meters.

    Returns:
        dict:
            A dictionary containing the Vega magnitude information:
            - "star [mag]": Vega magnitude of the star.
            - "sky [mag/arcsec2]": Vega magnitude of the sky per arcsecond squared.
            - "vega_flux [e/s]": Vega flux in electrons per second.
    """

    gridIngredients = pd.read_pickle(DATAFILES_DIR / GRID_FLUX_INGREDIENTS_NAME)
    vega = pd.read_csv(DATAFILES_DIR / VEGA_FILE, header=None, index_col=0)

    rsr = pd.read_csv(SRFile, header=None, index_col=0)
    rsr = rsr[1].rename("rsr")

    vega = vega[1].rename("vega")

    gridSauce = interpolate_dfs(WAVELENGTHS, rsr, gridIngredients, vega)

    gridSauce = gridSauce[(gridSauce["rsr"] > 0)]

    pwv = props_sky["pwv"]
    airmass = props_sky["airmass"]

    # lazy way to get atmosphere profile
    pwv = min(PWV_VALUES, key=lambda x: abs(x - pwv))
    airmass = min(AIRMASS_VALUES, key=lambda x: abs(x - airmass))

    atmosphere_trans = gridSauce[str(pwv) + "_" + str(airmass)]

    simStar = gridSauce["vega"]

    vega = simps(
        y=gridSauce["rsr"] * atmosphere_trans * simStar, x=gridSauce.index
    )  # e/s/m2

    return {
        "star [mag]": -2.5 * np.log10(N_star / (vega * A)),
        "sky [mag/arcsec2]": -2.5 * np.log10(sky_radiance / vega),
        "vega_flux [e/s]": vega * A,
    }
