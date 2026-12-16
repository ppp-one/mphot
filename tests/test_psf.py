import json

import numpy as np
import pytest

import mphot
import mphot.gaia
from mphot.psf import aperture_fraction

PROPS = {
    "plate_scale": 0.35,
    "N_dc": 0.2,
    "N_rn": 6.328,
    "well_depth": 64000,
    "well_fill": 0.7,
    "read_time": 10.5,
    "r0": 0.5,
    "r1": 0.14,
}
SKY = {"pwv": 2.5, "airmass": 1.1, "seeing": 1.4}  # 4 pixels
FWHM = 4.0
BETA = 2.5  # strong wings
NOISE_TERMS = ("Star", "Scintillation", "Sky", "Dark current", "Read noise")


@pytest.fixture(scope="module")
def props():
    name, _ = mphot.generate_system_response(
        "resources/systems/speculoos_Andor_iKon-L-936_-60.csv",
        "resources/filters/I+z.csv",
    )
    return {**PROPS, "name": name}


def image_of(profile, size=81, dx=0.0, dy=0.0, steps=11):
    """Integrate a star profile in each pixel of a square array."""
    sub = (np.arange(size * steps) + 0.5) / steps - 0.5 - size // 2
    r2 = (sub[None, :] - dx) ** 2 + (sub[:, None] - dy) ** 2
    return profile(r2).reshape(size, steps, size, steps).mean(axis=(1, 3))


def gauss(r2):
    sigma = FWHM / 2.355
    return np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)


def moffat(r2):
    a2 = FWHM**2 / (4 * (2 ** (1 / BETA) - 1))
    return (BETA - 1) / (np.pi * a2) * (1 + r2 / a2) ** -BETA


# ----------------------------------------------------------------------------
# No star shape: the results do not change


def test_results_without_a_star_shape_do_not_change(props):
    # Values from mphot 2.1.0, before the star shape was added.
    image, _, parts = mphot.get_precision(props, SKY, 3000, 20)
    assert parts["t [s]"] == pytest.approx(27.85959095227308, rel=1e-9)
    assert image["All"] == pytest.approx(0.0014594877976193603, rel=1e-9)
    assert parts["aperture fraction"] == 1


def test_a_gaussian_psf_agrees_with_the_default(props):
    image, _, parts = mphot.get_precision(props, SKY, 3000, 20)
    psf = image_of(gauss)
    with_psf, _, psf_parts = mphot.get_precision(props, {**SKY, "psf": psf}, 3000, 20)
    # The default aperture radius is 3 times the seeing.
    assert psf_parts["aperture fraction"] == pytest.approx(1, abs=1e-6)
    assert psf_parts["peak pixel fraction"] == pytest.approx(
        parts["peak pixel fraction"], rel=1e-3
    )
    assert with_psf["All"] == pytest.approx(image["All"], rel=1e-3)


# ----------------------------------------------------------------------------
# Light in the aperture


# From aperture_photometry in photutils, method="exact", for a centred star. The
# formula for a Moffat star gives up to 0.01 more in a small aperture, because
# it does not include the blur from the pixels.
PHOTUTILS = {1.3: 0.1635, 4: 0.7013, 6: 0.8662, 12.5: 0.9797, 30: 0.9984}


@pytest.mark.parametrize("radius", PHOTUTILS)
@pytest.mark.parametrize("dx, dy", [(0, 0), (0.5, 0.5), (3.3, -2.2)])
def test_aperture_fraction_agrees_with_photutils(radius, dx, dy):
    psf = image_of(moffat, size=301, dx=dx, dy=dy, steps=5)
    psf /= psf.sum()
    assert aperture_fraction(psf, radius) == pytest.approx(PHOTUTILS[radius], abs=0.003)


def test_noise_in_the_wings_does_not_move_the_aperture():
    psf = image_of(moffat, size=121)
    noise = np.random.default_rng(1).normal(0, 5e-4, psf.shape)
    noisy = psf + noise - noise.mean()
    assert aperture_fraction(noisy, 4) == pytest.approx(
        aperture_fraction(psf, 4), abs=0.01
    )


def test_only_the_light_in_the_aperture_counts(props):
    props = {**props, "ap_rad": 1.2}
    sky = {**SKY, "psf": image_of(moffat)}
    all_light, _, before = mphot.get_precision(props, SKY, 3000, 20, exp_time=10)
    some_light, _, after = mphot.get_precision(props, sky, 3000, 20, exp_time=10)
    part = after["aperture fraction"]

    assert 0.7 < part < 0.85
    # The sum of the star light does not change, and nor does the background.
    for key in ("N_star [e/s]", "N_sky [e/pix/s]", "pixels in aperture [pix]"):
        assert after[key] == before[key]
    ratio = {term: some_light[term] / all_light[term] for term in NOISE_TERMS}
    assert ratio["Star"] == pytest.approx(part**-0.5)
    assert ratio["Scintillation"] == pytest.approx(1)  # relative to the star
    for term in ("Sky", "Dark current", "Read noise"):
        assert ratio[term] == pytest.approx(1 / part)
    total = np.sqrt(sum(some_light[term] ** 2 for term in NOISE_TERMS))
    assert some_light["All"] == pytest.approx(total)


def test_a_psf_gives_a_best_aperture(props):
    # Without a psf, a smaller aperture is always better, because it has less
    # background and the same star light.
    radii = np.arange(0.3, 3.01, 0.1)

    def noise(sky):
        return [
            mphot.get_precision({**props, "ap_rad": r}, sky, 2600, 60)[0]["All"]
            for r in radii
        ]

    assert np.argmin(noise(SKY)) == 0
    assert 0 < np.argmin(noise({**SKY, "psf": image_of(moffat)})) < len(radii) - 1


# ----------------------------------------------------------------------------
# Saturation


def test_psf_peak_sets_the_saturation(props):
    image, _, parts = mphot.get_precision(props, SKY, 3000, 20)
    peak = parts["peak pixel fraction"]

    # The Gaussian value gives the default result.
    same, _, same_parts = mphot.get_precision(
        props, {**SKY, "psf_peak": peak}, 3000, 20
    )
    assert same_parts["t [s]"] == pytest.approx(parts["t [s]"])
    assert same["All"] == pytest.approx(image["All"])

    _, _, half = mphot.get_precision(props, {**SKY, "psf_peak": peak / 2}, 3000, 20)
    background = props["N_dc"] + parts["N_sky [e/pix/s]"]
    rate = parts["N_star [e/s]"] * peak / 2 + background
    assert half["t [s]"] == pytest.approx(0.7 * 64000 / rate)
    assert half["aperture fraction"] == 1


def test_psf_and_its_peak_give_the_same_saturation(props):
    psf = image_of(moffat)
    peak = psf.max() / psf.sum()
    for kwargs in ({}, {"exp_time": 5}):
        _, _, a = mphot.get_precision(props, {**SKY, "psf": psf}, 3000, 20, **kwargs)
        _, _, b = mphot.get_precision(
            props, {**SKY, "psf_peak": peak}, 3000, 20, **kwargs
        )
        assert a["t [s]"] == pytest.approx(b["t [s]"])
        assert a["peak well_fill"] == pytest.approx(b["peak well_fill"])


def test_saturation_magnitude_uses_the_star_shape(props):
    plan = mphot.get_exposure_extended("M51", props, SKY)
    _, _, parts = mphot.get_precision(props, SKY, 3000, 20)
    half = {**SKY, "psf_peak": parts["peak pixel fraction"] / 2}
    wide = mphot.get_exposure_extended("M51", props, half)
    key = "saturation magnitude [mag]"
    assert plan[key] - wide[key] == pytest.approx(2.5 * np.log10(2))


# ----------------------------------------------------------------------------
# Other options of get_precision


def test_the_scale_and_the_position_of_the_psf_are_not_important(props):
    centred = image_of(moffat)
    moved = np.roll(centred, (4, -3), axis=(0, 1)) * 5e4
    a, _, _ = mphot.get_precision(props, {**SKY, "psf": centred}, 3000, 20)
    b, _, _ = mphot.get_precision(props, {**SKY, "psf": moved}, 3000, 20)
    assert b["All"] == pytest.approx(a["All"], rel=1e-3)


def test_digital_binning_keeps_the_precision_with_a_psf(props):
    # The psf is on detector pixels, also if the image is binned.
    sky = {**SKY, "psf": image_of(moffat)}
    image, _, parts = mphot.get_precision(props, sky, 3000, 20)
    binned, _, binned_parts = mphot.get_precision(
        {**props, "pixel_binning": 2}, sky, 3000, 20
    )
    assert binned["All"] == pytest.approx(image["All"])
    assert binned_parts["aperture fraction"] == parts["aperture fraction"]


def test_gaia_calibration_does_not_depend_on_the_star_shape(props, monkeypatch):
    star = {
        "teff_gspphot": 3000.0,
        "parallax": 50.0,
        "phot_bp_mean_flux": 2e4,
        "phot_g_mean_flux": 1e5,
        "phot_rp_mean_flux": 1.5e5,
    }
    monkeypatch.setattr(mphot.gaia, "query_gaia_source", lambda *a, **k: star)
    sky = {**SKY, "psf": image_of(moffat)}
    _, _, plain = mphot.get_precision_gaia(props, SKY, source_id=1)
    _, _, shaped = mphot.get_precision_gaia(props, sky, source_id=1)
    assert shaped["N_star [e/s]"] == pytest.approx(plain["N_star [e/s]"])
    assert shaped["aperture fraction"] < 1
    assert shaped["t [s]"] > plain["t [s]"]


def test_components_are_json_serialisable(props):
    _, _, parts = mphot.get_precision(props, {**SKY, "psf": image_of(moffat)}, 3000, 20)
    json.dumps(parts)


@pytest.mark.parametrize(
    "shape, message",
    [
        ({"psf_peak": 0}, "psf_peak is a fraction"),
        ({"psf_peak": 4000}, "psf_peak is a fraction"),
        ({"psf_peak": float("nan")}, "psf_peak is a fraction"),
        ({"psf": np.ones(9)}, "2D array"),
        ({"psf": np.full((9, 9), np.nan)}, "NaN"),
        ({"psf": np.zeros((9, 9))}, "sum of psf"),
        ({"psf": image_of(moffat, size=15)}, "Use a larger array"),
        ({"psf": image_of(moffat), "psf_peak": 0.04}, "not both"),
    ],
)
def test_wrong_star_shapes_are_refused(props, shape, message):
    with pytest.raises(ValueError, match=message):
        mphot.get_precision(props, {**SKY, **shape}, 3000, 20)
