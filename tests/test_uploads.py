import numpy as np
import pytest

from ir_filter import tools, user_lib


@pytest.fixture
def user_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("IRFF_USER_LIBRARY", str(tmp_path / "user"))
    tools.get_library.cache_clear()
    yield tmp_path / "user"
    tools.get_library.cache_clear()


def _sample(T_at_1mm=0.5, n=1.5):
    """Flat absorber: measured T at 1 mm includes two-surface Fresnel loss."""
    R = ((n - 1) / (n + 1)) ** 2
    wn = np.linspace(4000, 600, 400)
    return wn, np.full_like(wn, 100 * T_at_1mm * (1 - R) ** 2)


def test_parses_comma_semicolon_tab_and_headers():
    wn, t = _sample()
    comma = "Wavenumber,%T\n" + "\n".join(f"{a},{b}" for a, b in zip(wn, t))
    semi = "# exported\n" + "\n".join(f"{a:.2f};{b:.3f}".replace(".", ",") for a, b in zip(wn, t))
    tab = "\n".join(f"{a}\t{b}\t0" for a, b in zip(wn, t))
    for text in (comma, semi, tab):
        info = user_lib.read_upload(text.encode(), "s.csv")
        assert info["n_points"] == 400 and info["xunits_guess"] == "cm-1"
        assert info["yunits_guess"] == "transmittance_percent"
        assert abs(info["x_range"][1] - 4000) < 0.1
    assert any("columns" in w for w in user_lib.read_upload(tab.encode(), "s.txt")["warnings"])


def test_rejects_bad_files():
    with pytest.raises(ValueError, match="No numeric"):
        user_lib.read_upload(b"hello\nworld", "x.csv")
    with pytest.raises(ValueError, match="at least"):
        user_lib.read_upload(b"1,2\n3,4\n", "x.csv")
    wn, t = _sample()
    info = user_lib.read_upload("\n".join(f"{a},{b}" for a, b in zip(wn, t)).encode(), "s.csv")
    with pytest.raises(ValueError, match="x units"):
        user_lib.build_spectrum(info, name="x", xunits="um", yunits="transmittance_percent")  # 4000 um
    with pytest.raises(ValueError, match="above 120"):
        user_lib.build_spectrum(info, name="x", xunits="cm-1", yunits="transmittance_fraction")


def test_calibrated_upload_rescales_with_thickness(user_dir):
    wn, t = _sample(T_at_1mm=0.5)
    info = user_lib.read_upload("\n".join(f"{a},{b}" for a, b in zip(wn, t)).encode(), "pmma.csv")
    s = user_lib.build_spectrum(info, name="My PMMA", xunits="cm-1", yunits="transmittance_percent",
                                thickness_mm=1.0, refractive_index=1.5)
    assert s.calibrated and "user_calibrated" in s.flags
    s = user_lib.add_user_spectrum(s, set())
    assert s.polymer_id == "USER-MY-PMMA"
    lib = tools.get_library()
    assert lib.get("USER-MY-PMMA").calibrated
    R = 0.04
    for d, internal in ((1.0, 0.5), (2.0, 0.25)):  # Beer-Lambert on the internal transmittance
        r = tools.screen_single_polymers([[3.0, 10.0]], [], 0.0, 0.01, None, [d], 200)
        c = next(c for c in r["candidates"] if c["ids"] == ["USER-MY-PMMA"])
        assert c["bands"][0]["mean_T"] == pytest.approx(internal * (1 - R) ** 2, rel=0.01)
    user_lib.delete_user_spectrum("USER-MY-PMMA")
    with pytest.raises(KeyError):
        tools.get_library().get("USER-MY-PMMA")


def test_unknown_thickness_is_ranking_only(user_dir):
    wn, t = _sample()
    info = user_lib.read_upload("\n".join(f"{a},{b}" for a, b in zip(wn, t)).encode(), "x.csv")
    for kw in ({"thickness_mm": None}, {"thickness_mm": 1.0, "technique": "atr_ftir"}):
        s = user_lib.build_spectrum(info, name="x", xunits="cm-1", yunits="transmittance_percent", **kw)
        assert not s.calibrated and "uncalibrated_thickness" in s.flags


def test_upload_api_roundtrip(user_dir):
    from fastapi.testclient import TestClient

    from ir_filter.server_api import app
    client = TestClient(app)
    wn, t = _sample()
    body = "\n".join(f"{a},{b}" for a, b in zip(wn, t)).encode()
    prev = client.post("/api/upload/preview", files={"file": ("s.csv", body, "text/csv")}).json()
    assert prev["xunits_guess"] == "cm-1" and len(prev["preview"]["x"]) <= 400
    r = client.post("/api/upload", files={"file": ("s.csv", body, "text/csv")},
                    data={"name": "Sheet A", "xunits": "cm-1", "yunits": "transmittance_percent",
                          "thickness_mm": "2"})
    assert r.status_code == 200, r.text
    assert r.json()["confidence"] == "calibrated_transmission"
    assert [p["polymer_id"] for p in client.get("/api/user_spectra").json()] == ["USER-SHEET-A"]
    assert client.delete("/api/user_spectra/PMMA-ZHANG-MITSUBISHI").status_code == 422  # not an upload
    assert client.delete("/api/user_spectra/USER-SHEET-A").status_code == 200
    assert client.get("/api/user_spectra").json() == []
