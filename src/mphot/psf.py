"""Fractions of the light of a star, from a measured point spread function."""

import numpy as np

# Pixels fainter than this fraction of the peak do not move the centre of the
# star. The noise in the wings of a measured star is below it.
CENTRE_THRESHOLD = 0.1
# Number of steps per pixel, along each axis, at the edge of the aperture.
SUBPIXELS = 20


def star_shape(props_sky: dict) -> tuple[np.ndarray | None, float | None]:
    """
    Read the optional star shape from the sky properties.

    Args:
        props_sky (dict): Sky properties, with at most one of "psf" and
            "psf_peak". See `get_precision`.

    Returns:
        tuple: The point spread function with a sum of 1, and the fraction of
            the light of the star in its brightest pixel. A value that the sky
            properties do not give is None.
    """

    psf = props_sky.get("psf")
    peak = props_sky.get("psf_peak")

    if psf is None:
        if peak is not None and not 0 < peak <= 1:
            raise ValueError(
                "psf_peak is a fraction of the light of the star, more than 0 and "
                f"not more than 1, got {peak}."
            )
        return None, peak

    if peak is not None:
        raise ValueError("Give psf or psf_peak, not both. The psf contains its peak.")

    psf = np.asarray(psf, dtype=float)
    if psf.ndim != 2:
        raise ValueError(f"psf must be a 2D array, got {psf.ndim} dimension(s).")
    if not np.isfinite(psf).all():
        raise ValueError("psf must not contain NaN or infinite values.")
    total = psf.sum()
    if total <= 0:
        raise ValueError("The sum of psf must be more than 0.")
    psf = psf / total
    return psf, float(psf.max())


def aperture_fraction(psf: np.ndarray, radius: float) -> float:
    """
    Fraction of the light of a star in a circular aperture.

    The centre of the aperture is the centroid of the star. The light of a pixel
    at the edge of the aperture is divided by area.

    Args:
        psf (np.ndarray): Point spread function with a sum of 1.
        radius (float): Aperture radius in pixels of the point spread function.

    Returns:
        float: Fraction of the light in the aperture.
    """

    y, x = np.indices(psf.shape)
    core = np.where(psf >= CENTRE_THRESHOLD * psf.max(), psf, 0.0)
    y0 = (core * y).sum() / core.sum()
    x0 = (core * x).sum() / core.sum()

    ny, nx = psf.shape
    room = 0.5 + min(y0, x0, ny - 1 - y0, nx - 1 - x0)
    if radius > room:
        raise ValueError(
            f"The aperture radius is {radius:.1f} pixels, but the psf array ends "
            f"{room:.1f} pixels from the centre of the star. Use a larger array or a "
            "smaller ap_rad."
        )

    # Pixels fully in the aperture count as 1, and pixels fully out of it as 0.
    distance = np.hypot(x - x0, y - y0)
    half_diagonal = np.sqrt(0.5)
    weight = (distance + half_diagonal <= radius).astype(float)

    edge = np.abs(distance - radius) < half_diagonal
    steps = (np.arange(SUBPIXELS) + 0.5) / SUBPIXELS - 0.5
    dx = (x[edge] - x0)[:, None, None] + steps[None, :, None]
    dy = (y[edge] - y0)[:, None, None] + steps[None, None, :]
    weight[edge] = (np.hypot(dx, dy) <= radius).mean(axis=(1, 2))

    return float((psf * weight).sum())
