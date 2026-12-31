"""Pruebas unitarias sinteticas y 100% offline para `tools/build_scal_split_manifest.py` y `tools/export_snapshot.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_scal_split_manifest as bssm  # noqa: E402
import export_snapshot  # noqa: E402
import verify_partition as vp  # noqa: E402
from tess_gaia_attribution.partitions import (  # noqa: E402
    PartitionManifest,
    ScalSplitManifest,
)


def _make_synthetic_parent_manifest() -> PartitionManifest:
    """Construye un PartitionManifest sintetico offline (Politica A)."""
    return PartitionManifest(
        version="c1-partition-policy-a-synth-v1",
        sectors_by_partition=vp.DEFAULT_SECTORS_BY_PARTITION,
        buffer_sectors=vp.build_default_buffer_sectors(vp.DEFAULT_SECTORS_BY_PARTITION),
        banned_from_test=vp.PAPER1_BANNED_SECTORS,
    ).sealed()


def test_build_audit_and_json_roundtrip_offline(tmp_path: Path) -> None:
    """Verifica generacion, auditoria, escritura JSON y round-trip SHA-256 en modo sintetico offline."""
    parent = _make_synthetic_parent_manifest()

    ok, manifest, report = bssm.run_scal_split_build_and_audit(
        parent,
        n_fibonacci=3000,
        nside=16,
        fit_fraction=0.70,
        guard_radius_arcsec=180.0,
        seed=20261228,
        version="c1-scal-split-nside16-synth-v1",
        cell_density_counts=None,
        use_tess_point=False,
    )

    assert ok, f"Auditoria sintetica fallo: {report.get('failures')}"
    assert manifest is not None
    assert manifest.density_source == "analytic_galactic_disk_proxy"
    assert set(manifest.fit_cells).isdisjoint(set(manifest.holdout_cells))
    assert 0.65 <= report["fit_cell_fraction"] <= 0.75
    assert report["low_b_guard_discard_fraction"] <= 0.25
    assert report["n_adversarial_points_tested"] > 0

    for split_name in ("S_cal_fit", "S_cal_holdout"):
        info = report["splits"][split_name]
        assert info["cameras"] == [1, 2, 3, 4]
        assert all(info["cadence_points"][c] > 0 for c in ("30min", "10min", "200s"))
        assert all(
            info["galactic_b_strata_points"][b] > 0
            for b in ("abs_b_lt_10", "abs_b_10_to_20", "abs_b_ge_20")
        )

    out_json = tmp_path / "scal_split_manifest_v1.json"
    out_json.write_text(
        json.dumps(manifest.to_dict(include_sha256=True), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    loaded_data = json.loads(out_json.read_text(encoding="utf-8"))
    reloaded = ScalSplitManifest.from_dict(loaded_data)
    assert reloaded.sha256 == manifest.sha256
    assert reloaded.compute_sha256() == manifest.sha256
    assert reloaded.parent_manifest_sha256 == parent.compute_sha256()


def test_cell_density_json_vs_default_proxy(tmp_path: Path) -> None:
    """Verifica soporte de --cell-density-json (`gaia_source_counts`) frente al proxy analitico."""
    parent = _make_synthetic_parent_manifest()
    parent_path = tmp_path / "parent_manifest_synth.json"
    parent_path.write_text(
        json.dumps(parent.to_dict(include_sha256=True), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Validar rechazo por defecto cuando el SHA-256 padre no es el oficial y aceptacion con flag
    with pytest.raises(ValueError, match="SHA-256 del manifiesto padre"):
        bssm.load_parent_manifest(parent_path, allow_custom_parent_sha=False)
    loaded_parent = bssm.load_parent_manifest(parent_path, allow_custom_parent_sha=True)
    assert loaded_parent.compute_sha256() == parent.compute_sha256()

    # Inyectar conteos sinteticos por celda sin g_flux
    density_map = {str(pix): float((pix % 37) + 1) for pix in range(12 * 16 * 16)}
    density_path = tmp_path / "cell_density_synth.json"
    density_path.write_text(json.dumps(density_map), encoding="utf-8")
    loaded_counts = bssm.load_cell_density_json(density_path)

    ok_proxy, m_proxy, _ = bssm.run_scal_split_build_and_audit(
        loaded_parent,
        n_fibonacci=2000,
        use_tess_point=False,
    )
    ok_gaia, m_gaia, _ = bssm.run_scal_split_build_and_audit(
        loaded_parent,
        n_fibonacci=2000,
        cell_density_counts=loaded_counts,
        use_tess_point=False,
    )

    assert ok_proxy and m_proxy is not None
    assert ok_gaia and m_gaia is not None
    assert m_proxy.density_source == "analytic_galactic_disk_proxy"
    assert m_gaia.density_source == "gaia_source_counts"
    assert m_proxy.sha256 != m_gaia.sha256


@pytest.mark.skipif(
    importlib.util.find_spec("tess_stars2px") is None,
    reason="tess-point no esta instalado en este entorno",
)
def test_build_scal_split_with_tess_point_lightweight(tmp_path: Path) -> None:
    """Prueba liviana con tess-point (n_fibonacci=1500) y escritura JSON via CLI."""
    parent = _make_synthetic_parent_manifest()
    parent_path = tmp_path / "parent_manifest_synth.json"
    parent_path.write_text(
        json.dumps(parent.to_dict(include_sha256=True), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    out_manifest = tmp_path / "scal_split_manifest_v1.json"

    rc = bssm.main(
        [
            "--parent-manifest",
            str(parent_path),
            "--allow-custom-parent-sha",
            "--n-fibonacci",
            "1500",
            "--write-manifest",
            str(out_manifest),
        ]
    )
    assert rc == 0
    assert out_manifest.exists()
    reloaded = ScalSplitManifest.from_dict(json.loads(out_manifest.read_text(encoding="utf-8")))
    assert reloaded.sha256 == reloaded.compute_sha256()
    assert reloaded.density_source == "analytic_galactic_disk_proxy"


def test_export_snapshot_limits_and_fixed_files() -> None:
    """Verifica MAX_FILE_BYTES >= 300_000 e inclusion de tools/build_scal_split_manifest.py."""
    assert export_snapshot.MAX_FILE_BYTES >= 300_000
    collected = export_snapshot.collect_source_files(REPO_ROOT)
    rel_paths = {p.relative_to(REPO_ROOT).as_posix() for p in collected}
    assert "tools/build_scal_split_manifest.py" in rel_paths
