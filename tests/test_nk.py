import numpy as np
import pytest

from ir_filter.engine.optics import fresnel_R, sheet_transmission
from ir_filter.ingest.nk import nk_to_spectrum, parse_refractiveindex_yml
from ir_filter.store import Library
from ir_filter.tools import DEFAULT_LIBRARY

YML = """# comment
REFERENCES: |
    A. Author. <a href="x">Journal</a>
COMMENTS: |
    Test grade.
DATA:
  - type: tabulated nk
    data: |
        0.50 1.50 1.0E-07
        1.00 1.49 1.0E-06
        3.40 1.45 0.5
        10.0 1.40 1.0E-03
"""


def test_parse_yml():
    d = parse_refractiveindex_yml(YML)
    assert list(d["wavelength_um"]) == [0.5, 1.0, 3.4, 10.0]
    assert d["references"] == "A. Author. Journal" and d["comments"] == "Test grade."


def test_formula_datasets_rejected():
    with pytest.raises(ValueError):
        parse_refractiveindex_yml("DATA:\n  - type: formula 2\n    coefficients: 1 2 3\n")


def test_neat_polymer_flag_can_be_suppressed():
    base = dict(wavelength_um=[0.5, 1.0, 3.4, 10.0], n=[1.5] * 4, k=[1e-7] * 4,
                polymer_id="T", name="T")
    assert "neat_polymer" in nk_to_spectrum(**base).flags  # polymers default to a neat-resin claim
    s = nk_to_spectrum(**base, extra_flags=["inorganic_window"], neat_polymer=False)
    assert s.flags == ["nk_derived", "inorganic_window"]  # crystals make no polymer claim


@pytest.mark.parametrize("d_mm", [0.01, 0.5, 1.0, 3.0])
def test_nk_transmission_matches_closed_form(d_mm):
    wl = np.array([0.5, 1.0, 3.4, 10.0])
    k = np.array([1e-7, 1e-6, 0.5, 1e-3])
    s = nk_to_spectrum(wl, np.full(4, 1.5), k, polymer_id="T", name="T")
    expected = (1 - fresnel_R(1.5)) ** 2 * np.exp(-4 * np.pi * k / wl * d_mm * 1000)
    assert np.allclose(sheet_transmission(s, d_mm).T, expected, rtol=1e-9, atol=1e-300)


def test_nk_strong_band_not_clipped_for_thin_films():
    # k = 0.5 at 3.4 µm gives A ~ 800 at 1 mm; a 1 µm film must still transmit ~16%.
    s = nk_to_spectrum([3.3, 3.4, 3.5], [1.5] * 3, [0.0, 0.5, 0.0], polymer_id="T", name="T")
    T = sheet_transmission(s, 0.001).T[1]
    assert T == pytest.approx(0.9216 * np.exp(-4 * np.pi * 0.5 / 3.4), rel=1e-3)
    assert not sheet_transmission(s, 0.001).saturated.any()


def test_no_transparent_region_uses_n_at_min_k_not_median():
    # All k > K_TRANSPARENT (no clear region) and n peaks on a 39 um resonance: the representative
    # n must come from the most transparent point (10 um, n=1.30), not the whole-range median (2.47).
    yml = """DATA:
  - type: tabulated nk
    data: |
        10.0 1.30 0.003
        20.0 0.54 0.115
        39.0 11.97 9.19
        50.0 3.64 0.078
"""
    d = parse_refractiveindex_yml(yml)
    s = nk_to_spectrum(d["wavelength_um"], d["n"], d["k"], polymer_id="T", name="T")
    assert s.refractive_index == pytest.approx(1.30)   # n at the transparency minimum
    assert s.refractive_index != pytest.approx(2.47)   # not the whole-range median


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_real_library_matches_known_visible_transmission():
    lib = Library.load(DEFAULT_LIBRARY)

    def vis(pid):
        tr = sheet_transmission(lib.get(pid), 3.0)
        m = (tr.wavelength_um >= 0.45) & (tr.wavelength_um <= 0.65)
        return tr.T[m].mean()

    assert vis("PMMA-ZHANG-MITSUBISHI") == pytest.approx(0.92, abs=0.02)  # datasheet ~92 %
    assert vis("PC-ZHANG") == pytest.approx(0.885, abs=0.02)  # datasheet ~88-89 %


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_crystals_are_inorganic_window_not_neat_polymer():
    lib = Library.load(DEFAULT_LIBRARY)
    crystals = ["NACL-QUERRY", "CSI-QUERRY", "ZNSE-QUERRY", "ZNS-QUERRY", "BAF2-QUERRY",
                "SAPPHIRE-E-QUERRY", "SAPPHIRE-O-QUERRY", "FUSED-SILICA-FRANTA", "YAG-FRANTA",
                "GAAS-FRANTA-300K", "SI-FRANTA-20C", "MGO-SYNOWICKI",
                "KCL-QUERRY", "CSBR-QUERRY", "CAF2-KAISER", "GASE-E-CHEN", "GASE-O-CHEN",
                "AS2S3-SYNOWICKI", "MGF2-FRANTA",
                "SIN3N4-KISCHKAT", "ALN-KISCHKAT", "GES2-SLAVICH", "CDTE-TREHARNE",
                "HFO2-FRANTA", "TA2O5-FRANTA-2025", "NB2O5-FRANTA", "GDF3-FRANTA", "CDS-TREHARNE",
                "SNSS2-ERMOLAEV", "SNSE-GUO-ALPHA", "SCALMGO4-STEFANIUK", "LAALO3-CHERNOVA",
                "BIFE03-KUMAR", "GE2SB2TE5-FRANTZ-AMORPH", "TB3GA5O12-FRANTA", "MGAL2O4-CHERNOVA",
                "CSPBBR3-BRENNAN", "SODALIME-KAMPTNER",
                "ZRO2-SYNOWICKI", "GEO2-NUNLEY", "SRF2-KAISER", "MAPBCL3-BRENNAN", "HFSE2-ZOTEV-E",
                "ALAS-RAKIC", "DOLOMITE-QUERRY-O", "CSPBI3-AFTENIEVA", "SNSE2-ERMOLAEV", "CU2O-QUERRY",
                "TIO2-ZHUKOVSKY", "ZNO-STELLING", "LU2O3-YAO", "FE2O3-QUERRY-O", "MAPBBR3-MCCLEESE",
                "CS2AGBIBR6-JOBESIS", "SE-CIESIELSKI", "SC2O3-BELOSLUDTSEV", "MOTE2-MUNKHBAT-O", "GAS-ZOTEV-O",
                "CSPBCL3-ZHANG", "OPTIWHITE-TREHARNE", "WO3-KULIKOVA", "CASO4-QUERRY-G", "NIPS3-ZOTEV",
                "RES2-MUNKHBAT-BETA", "WS2-ZOTEV-O", "MOO3-VOS", "PBI2-FRISENDA",
                "KRS5-CRYSTRAN", "CDTE-CRYSTRAN", "AMTIR1-AMI", "BDNL4-LIGHTPATH", "DIAMOND-CRYSTRAN",
                "KRS6-CRYSTRAN", "GLS-CRYSTRAN", "AMTIR6-AMI", "CALCITE-O-CRYSTRAN",
                "LAF3-O-CRYSTRAN", "QUARTZ-O-CRYSTRAN", "BD2-LIGHTPATH",
                 "GE2SB2TE5-FRANTZ-CRYSTAL", "BI2TE3-ERMOLAEV", "BI2SE3-ERMOLAEV", "PBSE-SUZUKI",
                 "MOS2-ERMOLAEV-1L", "MOSE2-MUNKHBAT-O", "WSE2-MUNKHBAT-O", "ZRSE2-ZOTEV-E",
                  "AL-ZNO-SHKONDIN", "CEF3-RODRIGUEZ-DE-MARCOS", "IN2O3-SNO2-KONIG"]
    assert all(lib.get(pid).flags == ["nk_derived", "inorganic_window"] for pid in crystals)
    assert "neat_polymer" in lib.get("PMMA-ZHANG-MITSUBISHI").flags  # polymers keep their claim
    assert sum(s.calibrated for s in lib.all()) == 132  # 35 polymers + 12 bulk windows + 7 semis + 78 IR-window crystals


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round12_pvp_and_tmd_entries():
    lib = Library.load(DEFAULT_LIBRARY)
    pvp = lib.get("PVP-KONIG")  # the last tabulated-nk organic: a visible-only neat polymer
    assert pvp.family == "vinyl" and pvp.calibrated
    assert pvp.flags == ["nk_derived", "neat_polymer", "visible_only"]
    assert pvp.coverage_um == pytest.approx((0.375, 1.0), abs=0.01)
    assert lib.get("RES2-MUNKHBAT-BETA").refractive_index > 3.5   # high-index IV-VI TMD
    assert lib.get("MOO3-VOS").refractive_index == pytest.approx(2.23, abs=0.05)  # canonical ALD MoO3


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round13_vendor_spec_windows():
    lib = Library.load(DEFAULT_LIBRARY)
    # The vendor-spec shelf (specs/): KRS-5 the mixed-halide LWIR window/ATR crystal (new family),
    # CdTe the far-IR window, two commercial chalcogenide glasses, and diamond the carbon crystal.
    krs5 = lib.get("KRS5-CRYSTRAN")
    assert krs5.family == "mixed halide" and krs5.calibrated
    assert krs5.coverage_um == pytest.approx((0.556, 24.6), abs=0.01)
    # KRS-5 is essentially transparent to 24.6 um: T sits at its (n=2.61) reflection floor everywhere.
    tr = sheet_transmission(krs5, 1.0)
    m = (tr.wavelength_um >= 3.0) & (tr.wavelength_um <= 20.0)
    assert tr.T[m].min() == pytest.approx(tr.T[m].max(), abs=0.01)
    cdte = lib.get("CDTE-CRYSTRAN")
    assert cdte.coverage_um == pytest.approx((16.0, 38.0), abs=0.01)  # the far-IR window
    assert lib.get("AMTIR1-AMI").family == "chalcogenide glass"
    assert lib.get("BDNL4-LIGHTPATH").refractive_index == pytest.approx(2.64, abs=0.01)
    dia = lib.get("DIAMOND-CRYSTRAN")
    assert dia.family == "carbon crystal" and dia.coverage_um == pytest.approx((0.24, 24.8), abs=0.01)
    # Diamond's two-phonon band: a weak absorption bump near 5.5 um on an otherwise transparent crystal.
    tr = sheet_transmission(dia, 1.0)
    m = (tr.wavelength_um > 4.5) & (tr.wavelength_um < 6.5)
    band_min = tr.T[m].min()
    m2 = (tr.wavelength_um > 10.0) & (tr.wavelength_um < 20.0)
    assert band_min < 0.25 and band_min < tr.T[m2].mean() - 0.3  # the band dips well below the floor


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round14_more_vendor_spec_windows():
    lib = Library.load(DEFAULT_LIBRARY)
    # More of the vendor-spec shelf: KRS-6 the KRS-5 sibling, GLS and AMTIR-6 two more
    # chalcogenide glasses, and the calcite / LaF3 / quartz o-rays from the Crystran handbook.
    krs6 = lib.get("KRS6-CRYSTRAN")
    assert krs6.family == "mixed halide" and krs6.calibrated
    assert krs6.coverage_um == pytest.approx((0.376, 22.2), abs=0.01)
    # KRS-6 is transparent from ~2 to 16 um: T sits at its (n~2.29) reflection floor everywhere;
    # beyond 16 um a mild multiphonon rise starts.
    tr = sheet_transmission(krs6, 1.0)
    m = (tr.wavelength_um >= 2.0) & (tr.wavelength_um <= 16.0)
    assert tr.T[m].min() == pytest.approx(tr.T[m].max(), abs=0.005)
    assert tr.T[m].min() > tr.T[tr.wavelength_um >= 20.0].max() - 0.005  # the far end dips below
    assert lib.get("GLS-CRYSTRAN").family == "chalcogenide glass"
    assert lib.get("AMTIR6-AMI").coverage_um == pytest.approx((0.644, 8.0), abs=0.01)
    calc = lib.get("CALCITE-O-CRYSTRAN")
    assert calc.family == "carbonate"  # the dolomite sibling
    assert calc.coverage_um == pytest.approx((0.19, 5.5), abs=0.01)
    # Calcite is transparent from 0.25 to ~1.9 um; CO3 overtone bands take over beyond that.
    tr = sheet_transmission(calc, 1.0)
    floor = (1 - fresnel_R(calc.refractive_index)) ** 2
    m = (tr.wavelength_um >= 0.35) & (tr.wavelength_um <= 1.8)
    assert tr.T[m].min() > floor - 0.03
    assert tr.T[tr.wavelength_um >= 4.0].min() < 0.3
    laf3 = lib.get("LAF3-O-CRYSTRAN")
    assert laf3.family == "fluoride crystal" and laf3.refractive_index < 1.7  # low-index far-IR window
    assert laf3.coverage_um == pytest.approx((0.256, 15.0), abs=0.01)
    quartz = lib.get("QUARTZ-O-CRYSTRAN")
    assert quartz.family == "quartz crystal"
    assert quartz.coverage_um == pytest.approx((0.19, 5.0), abs=0.01)
    # Quartz is transparent from 0.19 to ~2.8 um; the lattice band from ~3.5 to 5 um cuts it off.
    tr = sheet_transmission(quartz, 1.0)
    floor = (1 - fresnel_R(quartz.refractive_index)) ** 2
    m = (tr.wavelength_um >= 0.25) & (tr.wavelength_um <= 2.8)
    assert tr.T[m].min() > floor - 0.025
    assert tr.T[tr.wavelength_um >= 4.9].min() < 0.05


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round15_bd2_and_vendor_merges():
    lib = Library.load(DEFAULT_LIBRARY)
    # BD-2 (Lightpath "Black Diamond-2", Ge28Sb12Se60): another moldable chalcogenide glass
    # with a tabulated nk table, transparent to 14 um (BD-6 is formula-n only).
    bd2 = lib.get("BD2-LIGHTPATH")
    assert bd2.family == "chalcogenide glass" and bd2.calibrated
    assert bd2.coverage_um == pytest.approx((3.0, 14.0), abs=0.01)
    assert bd2.refractive_index == pytest.approx(2.61, abs=0.01)
    tr = sheet_transmission(bd2, 1.0)
    m = (tr.wavelength_um >= 4.0) & (tr.wavelength_um <= 11.0)
    assert tr.T[m].min() == pytest.approx(tr.T[m].max(), abs=0.01)  # flat at the reflection floor
    # The Crystran merges: CaF2 gains its transparent short end (the Kaiser table alone is the
    # resonance-dominated, effectively opaque 10-80 um phonon table). The stored n is now the
    # UV-weighted median of the dense 0.12-0.25 um cluster, as with the quartz o-ray.
    caf2 = lib.get("CAF2-KAISER")
    assert caf2.coverage_um == pytest.approx((0.12, 80.0), abs=0.01)
    assert caf2.refractive_index == pytest.approx(1.52, abs=0.02)
    tr = sheet_transmission(caf2, 1.0)
    floor = (1 - fresnel_R(caf2.refractive_index)) ** 2
    m = (tr.wavelength_um >= 3.0) & (tr.wavelength_um <= 8.0)
    assert tr.T[m].min() > floor - 0.02  # the new 3-8 um MWIR window sits at the reflection floor
    assert tr.T[(tr.wavelength_um >= 25.0) & (tr.wavelength_um <= 45.0)].max() < 0.01  # Kaiser's resonance kept


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round16_last_tabulated_absorbers():
    lib = Library.load(DEFAULT_LIBRARY)
    # The crystalline phase of the phase-change alloy, beside the transparent amorphous one:
    # same composition, same family, opposite optical role -- opaque 0.35-32.4 um, n~5.8.
    gst = lib.get("GE2SB2TE5-FRANTZ-CRYSTAL")
    assert gst.family == "phase-change chalcogenide" and gst.calibrated
    assert gst.coverage_um == pytest.approx((0.35, 32.4), abs=0.01)
    assert lib.get("GE2SB2TE5-FRANTZ-AMORPH").family == "phase-change chalcogenide"
    tr = sheet_transmission(gst, 0.05)
    m = (tr.wavelength_um >= 0.4) & (tr.wavelength_um <= 10.0)
    assert tr.T[m].max() < 0.01  # a pure absorber: no window anywhere on its range
    # The two bismuth chalcogenides (new "V-VI semiconductor" family) and PbSe (IV-VI absorber):
    # strong absorbers, all opaque across their whole coverage.
    for pid, cov, n_hi in [("BI2TE3-ERMOLAEV", (0.45, 1.5), 7.4),
                           ("BI2SE3-ERMOLAEV", (0.29, 3.3), 5.2),
                           ("PBSE-SUZUKI", (0.23, 1.08), 5.2)]:
        s = lib.get(pid)
        assert s.coverage_um == pytest.approx(cov, abs=0.01)
        assert s.refractive_index > n_hi - 0.3 and s.refractive_index <= n_hi
        tr = sheet_transmission(s, 0.05)
        assert tr.T.max() < 0.01


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round17_tmd_shelf_completion():
    lib = Library.load(DEFAULT_LIBRARY)
    # The last tabulated-nk TMDs: MoS2 (monolayer, the widest window in the shelf), MoSe2 and
    # WSe2 (few-layer o-rays), ZrSe2 (k=0 everywhere -- a pure window). With SnSe2, MoTe2, ReS2
    # and WS2 already in the library, the family is complete.
    mos2 = lib.get("MOS2-ERMOLAEV-1L")
    assert mos2.family == "IV-VI semiconductor" and mos2.calibrated
    assert mos2.coverage_um == pytest.approx((0.29, 3.3), abs=0.01)
    assert mos2.refractive_index > 3.5  # high-index TMD
    # Above the A/B exciton edge (~0.7 um) it transmits flat to 3.3 um: at 1 mm the whole
    # 1.0-3.0 um span sits at the (n~3.64) reflection floor.
    tr = sheet_transmission(mos2, 1.0)
    m = (tr.wavelength_um >= 1.0) & (tr.wavelength_um <= 3.0)
    assert tr.T[m].min() == pytest.approx(tr.T[m].max(), abs=0.005)
    assert tr.T[m].min() > 0.4  # floor of a high-index crystal, not an absorber
    for pid, n_hi in [("MOSE2-MUNKHBAT-O", 4.3), ("WSE2-MUNKHBAT-O", 4.1)]:
        s = lib.get(pid)
        assert s.family == "IV-VI semiconductor" and s.calibrated
        assert s.coverage_um == pytest.approx((0.3, 1.69), abs=0.01)
        assert s.refractive_index > n_hi - 0.3 and s.refractive_index <= n_hi
        tr = sheet_transmission(s, 1.0)
        m = (tr.wavelength_um >= 1.2) & (tr.wavelength_um <= 1.65)
        assert tr.T[m].min() == pytest.approx(tr.T[m].max(), abs=0.05)  # near-flat window (MoSe2 keeps an exciton tail)
        assert tr.T[tr.wavelength_um <= 0.9].max() < 0.05                # exciton absorption below
    zrse2 = lib.get("ZRSE2-ZOTEV-E")
    assert zrse2.coverage_um == pytest.approx((0.36, 1.0), abs=0.01)
    assert zrse2.refractive_index == pytest.approx(2.25, abs=0.02)
    tr = sheet_transmission(zrse2, 1.0)
    assert tr.T.min() == pytest.approx(tr.T.max(), abs=1e-6)  # k=0: T at the floor everywhere


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_round18_last_windows_and_conductor():
    lib = Library.load(DEFAULT_LIBRARY)
    # Round 18: the last real tabulated-nk materials outside the TMD shelf -- an Al:ZnO
    # nanopillar metamaterial (the library's only mid/far-IR absorber), a CeF3 film edge,
    # ITO-family In2O3-SnO2, and the conducting polymer PEDOT:PSS.
    alzno = lib.get("AL-ZNO-SHKONDIN")
    assert alzno.family == "oxide crystal" and alzno.calibrated
    assert alzno.coverage_um == pytest.approx((2.0, 20.0), abs=0.01)
    assert alzno.refractive_index < 1.0  # an effective medium: below any dense solid
    tr = sheet_transmission(alzno, 0.05)
    assert tr.T.max() < 0.001  # a pure 2-20 um absorber: nothing gets through even at 50 um
    cef3 = lib.get("CEF3-RODRIGUEZ-DE-MARCOS")
    assert cef3.family == "fluoride crystal" and cef3.calibrated
    assert cef3.coverage_um == pytest.approx((0.03, 2.02), abs=0.01)
    assert cef3.refractive_index == pytest.approx(1.62, abs=0.02)
    tr = sheet_transmission(cef3, 0.05)
    m_edge = (tr.wavelength_um >= 0.5) & (tr.wavelength_um <= 0.6)
    m_win = tr.wavelength_um >= 1.9
    assert tr.T[m_edge].max() < 0.05 and tr.T[m_win].max() > 0.5  # the absorption edge, end to end
    tr1 = sheet_transmission(cef3, 1.0)
    m_vis = (tr1.wavelength_um >= 0.4) & (tr1.wavelength_um <= 0.6)
    assert tr1.T[m_vis].max() < 1e-4  # at 1 mm the edge closes: opaque through the visible
    ito = lib.get("IN2O3-SNO2-KONIG")
    assert ito.family == "oxide crystal" and ito.calibrated
    assert ito.coverage_um == pytest.approx((0.25, 1.0), abs=0.01)
    assert ito.refractive_index == pytest.approx(1.83, abs=0.02)
    tr = sheet_transmission(ito, 0.05)
    m_green = (tr.wavelength_um >= 0.5) & (tr.wavelength_um <= 0.65)
    m_uv = (tr.wavelength_um >= 0.26) & (tr.wavelength_um <= 0.30)
    assert tr.T[m_green].max() > 0.02 and tr.T[m_uv].max() < 0.001  # thin-film TCO: green window, UV edge
    assert sheet_transmission(ito, 0.1).T.max() < 0.01  # 100 um is already opaque
    pedot = lib.get("PEDOT-PSS-CHEN")
    assert pedot.family == "conjugated polymer" and pedot.calibrated
    assert pedot.flags == ["nk_derived", "neat_polymer", "thin_film_semiconductor"]
    assert pedot.coverage_um == pytest.approx((0.30, 1.10), abs=0.01)
    assert pedot.refractive_index == pytest.approx(1.57, abs=0.02)
    tr = sheet_transmission(pedot, 0.05)
    m_nuv = (tr.wavelength_um >= 0.30) & (tr.wavelength_um <= 0.40)
    m_nir = (tr.wavelength_um >= 0.9) & (tr.wavelength_um <= 1.10)
    assert tr.T[m_nuv].max() > 0.3 and tr.T[m_nir].max() < 0.001  # near-UV window, red/NIR edge


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_semiconductors_are_bulk_semiconductor_not_neat_polymer():
    lib = Library.load(DEFAULT_LIBRARY)
    semis = ["GE-AMOTCHKINA", "INSB-ADACHI", "INAS-ADACHI", "GASB-ADACHI",
             "INP-ADACHI", "GAP-ADACHI", "ALSB-ADACHI"]
    assert all(lib.get(pid).flags == ["nk_derived", "bulk_semiconductor"] for pid in semis)
    # Ge is the LWIR thermal-camera window; the III-V set spans 0.2-12.4 um
    assert lib.get("GE-AMOTCHKINA").coverage_um == pytest.approx((0.4, 25.0), abs=0.01)
    assert lib.get("INSB-ADACHI").coverage_um == pytest.approx((0.207, 12.4), abs=0.01)


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_compare_materials_semiconductor_is_reflection_limited(monkeypatch):
    from ir_filter import tools
    monkeypatch.setenv("IRFF_LIBRARY", str(DEFAULT_LIBRARY))  # conftest forces demo; use the real library here
    tools.get_library.cache_clear()
    lib = Library.load(DEFAULT_LIBRARY)
    ge = lib.get("GE-AMOTCHKINA")
    out = tools.compare_materials(["GE-AMOTCHKINA", "PMMA-ZHANG-MITSUBISHI"], thickness_mm=3.0,
                                  pass_bands_um=[[8.0, 12.0]])
    mats = {m["polymer_id"]: m for m in out["materials"]}
    assert mats["GE-AMOTCHKINA"]["reflection_floor"] == pytest.approx((1 - fresnel_R(ge.refractive_index)) ** 2, abs=1e-3)
    ge_pass = next(b for b in mats["GE-AMOTCHKINA"]["bands"] if b["kind"] == "pass")
    # Ge is essentially transparent over 8-12 um: T sits at its reflection floor, headroom ~ 0
    assert ge_pass["mean_T"] <= mats["GE-AMOTCHKINA"]["reflection_floor"] + 1e-3
    assert 0.0 <= ge_pass["headroom_below_floor"] < 0.05


SPLIT = """DATA:
  - type: tabulated n
    data: |
        0.4 1.80
        1.0 1.70
  - type: tabulated k
    data: |
        0.5 1.0E-03
        0.8 2.0E-05
"""


def test_split_n_and_k_blocks_interpolate_n_onto_k_grid():
    d = parse_refractiveindex_yml(SPLIT)
    assert list(d["wavelength_um"]) == [0.5, 0.8]
    assert d["n"] == pytest.approx([1.7833, 1.7333], abs=1e-3)
    assert d["k"] == pytest.approx([1e-3, 2e-5])
