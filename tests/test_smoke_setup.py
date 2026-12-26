"""Verificacion inicial del paquete y de las constantes congeladas de C1."""

from tess_gaia_attribution import (
    C1Constants,
    RUNTIME_PROFILES,
    RuntimeProfile,
    __version__,
)


def test_package_version_and_frozen_thresholds() -> None:
    c = C1Constants()
    assert __version__ == "0.2.0"
    assert c.gaia_min_sep_arcsec == 0.80
    assert c.al_mask_arcsec == 0.80
    assert c.ac_mask_arcsec == 1.50
    assert c.scan_mask_max_sep_arcsec == 2.5
    assert c.bprp_min_sep_arcsec == 3.5
    assert c.gaia_min_sep_arcsec < c.scan_mask_max_sep_arcsec < c.bprp_min_sep_arcsec
    assert c.min_clean_epochs == 10
    assert c.gh_order_1d == 3
    assert c.s0_scope_fraction_floor == 0.05


def test_runtime_profiles() -> None:
    expected_names = {"local_i3_8gb", "colab_cpu", "colab_high_ram", "colab_gpu"}
    assert set(RUNTIME_PROFILES.keys()) == expected_names
    for profile in RUNTIME_PROFILES.values():
        assert isinstance(profile, RuntimeProfile)
    assert RUNTIME_PROFILES["local_i3_8gb"].use_gpu is False
    assert RUNTIME_PROFILES["colab_cpu"].use_gpu is False
    assert RUNTIME_PROFILES["colab_high_ram"].use_gpu is False
    assert RUNTIME_PROFILES["colab_gpu"].use_gpu is True
    assert RUNTIME_PROFILES["local_i3_8gb"].n_workers <= 2
