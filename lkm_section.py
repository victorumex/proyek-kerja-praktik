# -*- coding: utf-8 -*-
"""
Bagian LKM (Lembaga Keuangan Mikro) untuk Dashboard Dana Pensiun & LKM
(Karya Kerja Praktik - OJK Jawa Timur - ITS).

Cara pakai (dari app.py):
    import lkm_section
    lkm_section.render(ui)      # ui = SimpleNamespace berisi helper & palet dari app.py

Sumber data : file CSV "Lembaga Keuangan Mikro (LKM) Konvensional ... .csv" di folder data/
Satuan      : Rp miliar (M) kecuali dinyatakan lain (bagian Dana Pensiun memakai Rp triliun)
Semua angka pada teks temuan dihitung otomatis dari data, tidak ada angka yang ditulis manual.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# =====================================================================
# 0. KONSTANTA
# =====================================================================
BLN = {"01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr", "05": "Mei", "06": "Jun",
       "07": "Jul", "08": "Agu", "09": "Sep", "10": "Okt", "11": "Nov", "12": "Des"}

# Nama provinsi di file OJK tidak konsisten (D.I.Y / DIY, NTB / Nusa Tenggara Barat): disatukan di sini.
NAMA_PROV = {"D.I.Y": "D.I. Yogyakarta", "DIY": "D.I. Yogyakarta", "NTB": "Nusa Tenggara Barat"}
GEO_KHUSUS = {"D.I. Yogyakarta": "DAERAH ISTIMEWA YOGYAKARTA"}   # selain ini: nama.upper()
JATIM = "Jawa Timur"

KATA_FILE = {                     # kata kunci nama file (huruf kecil)
    "aset": ("total", "aset"), "liab": ("total", "liabilitas"), "ekuitas": ("total", "ekuitas"),
    "entitas": ("jumlah", "entitas"), "usaha": ("kegiatan", "usaha"),
    "lr": ("laba", "rugi"), "pk": ("posisi", "keuangan"), "rasio": ("rasio", "keuangan"),
}
KOLOM_NILAI = {"aset": "Total Aset", "liab": "Total Liabilitas", "ekuitas": "Total Ekuitas",   # nama kolom nilai pada CSV
               "entitas": "Jumlah Entitas"}
KU_NAMA = {"Penempatan Dana": "penempatan", "Pinjaman Yang Diberikan": "pinjaman",
           "Pinjaman Yang Diterima": "pinj_diterima", "Simpanan Atau Tabungan": "simpanan"}
PK = {"1000": "kas", "1100": "penempatan_bank", "1170": "pinjaman_neto", "1180": "pinj_masy", "1190": "pinj_lkm",
      "1200": "cad_pinj", "1210": "ati", "1220": "akum_ati", "1250": "aset_lain", "1260": "aset",
      "1270": "utang_segera", "1280": "simpanan_n", "1290": "tabungan", "1300": "deposito",
      "1310": "pinj_diterima_n", "1320": "liab_lain", "1330": "liabilitas", "1340": "modal", "1380": "cadangan",
      "1410": "saldo_laba", "1420": "saldo_awal", "1430": "shu_neraca", "1440": "ekuitas"}
LR = {"2000": "pend_bunga", "2100": "pend_lain", "2110": "pend_op", "2120": "beban_bunga", "2130": "beban_tk",
      "2170": "beban_susut", "2180": "beban_amort", "2190": "beban_ckpn", "2200": "beban_lain",
      "2210": "beban_op", "2220": "laba_op", "2270": "shu"}

FITUR = ["aset", "eq_ratio", "ldr", "aset_ent"]
LABEL_FITUR = {"aset": "Total aset (Rp M)", "eq_ratio": "Ekuitas/Aset (%)",
               "ldr": "Pinjaman/Simpanan (%)", "aset_ent": "Aset per LKM (Rp M)"}
K_PILIHAN = 3          # keputusan tim: k = 3 (dibandingkan dengan k = 2 dan 4 lewat Silhouette)


def lab(b):
    return BLN[b[-2:]]


def lab_penuh(b):
    return f"{BLN[b[-2:]]} {b[:4]}"


def rp(ui, x, d=1):
    """Rupiah miliar bertanda: Rp12,2 M / -Rp12,2 M"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return ("-" if x < 0 else "") + "Rp" + ui.angka(abs(x), d) + " M"


def tabel(df):
    """st.dataframe lintas versi Streamlit (parameter lebar berganti nama)."""
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


def geo_nama(p):
    return GEO_KHUSUS.get(p, p.upper())


# =====================================================================
# 1. MEMUAT DATA (parser untuk format ekspor Portal Data OJK)
# =====================================================================
def _cari(data_dir, kata):
    kand = [p for p in Path(data_dir).glob("*.csv")
            if "lkm" in p.name.lower() and all(k in p.name.lower() for k in kata)]
    return max(kand, key=lambda p: p.stat().st_mtime) if kand else None


def _baca(path):
    return pd.read_csv(path)


def _prov_bersih(s):
    return s.astype(str).str.strip().replace(NAMA_PROV)


def _tabel_provinsi(path, nama, kolom):
    """CSV per provinsi x badan hukum (PT / Koperasi) -> long: provinsi, bulan, nama.
    Baris badan hukum dijumlahkan per provinsi agar sama dengan total provinsi pada laporan OJK."""
    d = _baca(path)
    d["provinsi"] = _prov_bersih(d["DATI1"])
    d["bulan"] = d["Bulan"].astype(str).str.strip()
    d[nama] = pd.to_numeric(d[kolom], errors="coerce")
    d = d[d.bulan.str.match(r"^\d{4}-\d{2}$")]
    # nama provinsi ganda (mis. DIY & D.I.Y) dan badan hukum dijumlahkan; sel kosong semua tetap kosong
    return d.groupby(["provinsi", "bulan"], as_index=False)[nama].sum(min_count=1)


def _kegiatan_usaha(path):
    """CSV kegiatan usaha per provinsi x badan hukum x bulan, satu kolom per metrik."""
    d = _baca(path)
    d["provinsi"] = _prov_bersih(d["DATI1"])
    d["bulan"] = d["Bulan"].astype(str).str.strip()
    d = d[d.bulan.str.match(r"^\d{4}-\d{2}$")]
    for m in KU_NAMA:
        d[KU_NAMA[m]] = pd.to_numeric(d[m], errors="coerce")
    kol = sorted(KU_NAMA.values())
    return d.groupby(["provinsi", "bulan"], as_index=False)[kol].sum(min_count=1)


def _akun(path, peta, kolom):
    """Laporan (baris = akun berkode 4 digit, per provinsi x badan hukum) -> DataFrame index bulan,
    kolom = nama pendek (Rp miliar). Nilai seluruh provinsi dan badan hukum dijumlahkan menjadi nasional."""
    d = _baca(path)
    d["kode"] = d["Jenis Akun"].astype(str).str.extract(r"^\s*(\d{4})\s*-", expand=False)
    d = d[d.kode.isin(peta)].copy()
    d["bulan"] = d["Bulan"].astype(str).str.strip()
    d["nilai"] = pd.to_numeric(d[kolom], errors="coerce")
    w = d.groupby(["bulan", "kode"]).nilai.sum(min_count=1).unstack("kode") / 1e9
    w = w[[k for k in peta if k in w.columns]].rename(columns=peta)
    w.columns.name = w.index.name = None
    return w[w.index.str.match(r"^\d{4}-\d{2}$")]


def _turunan(df):
    df = df.copy()
    df["eq_ratio"] = df["ekuitas"] / df["aset"].replace(0, np.nan) * 100
    df["ldr"] = df["pinjaman"] / df["simpanan"].replace(0, np.nan) * 100
    df["aset_ent"] = df["aset"] / df["entitas"].replace(0, np.nan)
    return df


def _tanda_file(data_dir):
    """Tanda (nama, waktu ubah) file LKM agar cache otomatis diperbarui bila file CSV diganti."""
    return tuple((p.name, p.stat().st_mtime) for k in KATA_FILE.values() if (p := _cari(data_dir, k)) is not None)


@st.cache_data(show_spinner="Memuat data LKM...")
def muat_lkm(data_dir: str, tanda: tuple = ()):
    """Mengembalikan dict(P=panel provinsi x bulan, N=deret nasional, info=catatan file) atau pesan galat."""
    f = {k: _cari(data_dir, v) for k, v in KATA_FILE.items()}
    wajib = ["aset", "liab", "ekuitas", "entitas", "usaha", "lr", "pk"]
    hilang = [k for k in wajib if f[k] is None]
    if hilang:
        return dict(galat=f"File LKM tidak ditemukan di folder '{data_dir}': {', '.join(hilang)}.")

    P = None
    for nama, kunci in [("aset", "aset"), ("liabilitas", "liab"), ("ekuitas", "ekuitas"), ("entitas", "entitas")]:
        t = _tabel_provinsi(f[kunci], nama, KOLOM_NILAI[kunci])
        P = t if P is None else P.merge(t, on=["provinsi", "bulan"], how="outer")
    P = P.merge(_kegiatan_usaha(f["usaha"]), on=["provinsi", "bulan"], how="outer")
    # CSV hanya memuat baris yang ada datanya; lengkapi seluruh kombinasi provinsi x bulan (kosong = NaN)
    # agar provinsi tanpa data pada bulan tertentu tetap terdeteksi pada catatan kualitas data.
    P = (P.set_index(["provinsi", "bulan"])
          .reindex(pd.MultiIndex.from_product([sorted(P.provinsi.unique()), sorted(P.bulan.unique())],
                                              names=["provinsi", "bulan"]))
          .reset_index())
    for c in ["aset", "liabilitas", "ekuitas", "penempatan", "pinjaman", "pinj_diterima", "simpanan"]:
        P[c] = P[c] / 1e9                                   # Rp -> Rp miliar
    P = _turunan(P).sort_values(["provinsi", "bulan"]).reset_index(drop=True)

    pk, lr = _akun(f["pk"], PK, "Posisi Keuangan"), _akun(f["lr"], LR, "Laba Rugi")
    N = pk.join(lr, how="outer")
    ent = P.groupby("bulan").entitas.sum(min_count=1)
    pu = P.groupby("bulan")[["pinjaman", "simpanan"]].sum(min_count=1)       # sumber LDR yang konsisten dgn provinsi
    N["entitas"], N["pinjaman"], N["simpanan"] = ent, pu.pinjaman, pu.simpanan
    N["pinjaman_bruto"] = N["pinj_masy"].fillna(0) + N["pinj_lkm"].fillna(0)
    N["ldr"] = N["pinjaman"] / N["simpanan"].replace(0, np.nan) * 100
    N["eq_ratio"] = N["ekuitas"] / N["aset"] * 100
    N["bopo"] = N["beban_op"] / N["pend_op"] * 100
    N["ckpn_pinjaman"] = -N["cad_pinj"] / N["pinj_masy"] * 100            # penyisihan / pinjaman kpd masyarakat
    N["ckpn_pend"] = N["beban_ckpn"] / N["pend_op"] * 100
    N["roa"] = N["shu"] / N["aset"] * 100
    N["roe"] = N["shu"] / N["ekuitas"] * 100
    N["liab_lain_total"] = N["liabilitas"] - N["simpanan_n"] - N["pinj_diterima_n"]
    N["selisih_liab"] = N["liab_lain_total"] - N["utang_segera"] - N["liab_lain"]     # tak terjelaskan komponen
    N["aset_ent"] = N["aset"] / N["entitas"]

    info = {"rasio_bulan": None, "dst_kosong": None}
    if f["rasio"] is not None:                                            # hanya untuk catatan kualitas data
        d = _baca(f["rasio"])
        info["rasio_bulan"] = sorted(str(x) for x in d["Bulan"].dropna().unique())
    return dict(P=P, N=N, info=info)


# =====================================================================
# 2. ANALISIS
# =====================================================================
def nasional(P):
    """Jumlah semua provinsi per bulan (untuk perbandingan Jawa Timur vs nasional)."""
    g = P.groupby("bulan")[["aset", "liabilitas", "ekuitas", "entitas", "penempatan", "pinjaman",
                            "pinj_diterima", "simpanan"]].sum(min_count=1)
    return _turunan(g).reset_index()


def top_grup(P, bulan, kolom, n=5):
    d = P[P.bulan == bulan].dropna(subset=[kolom])
    top = d.nlargest(n, kolom).provinsi.tolist()
    return top


def hitung_klaster(P, bulan, k=K_PILIHAN):
    """K-Means pada provinsi yang punya data lengkap di `bulan` (log1p + StandardScaler)."""
    d = P[P.bulan == bulan].set_index("provinsi")[FITUR].replace([np.inf, -np.inf], np.nan)
    layak = d.dropna()
    layak = layak[(layak >= 0).all(axis=1)]
    dikecualikan = {p: "tidak ada data lengkap pada bulan ini" for p in sorted(set(P.provinsi) - set(layak.index))}
    # log1p bergantung pada satuan: ukuran (aset) dipakai dalam Rupiah penuh sehingga log1p ~ log; rasio dalam persen.
    X = layak.copy()
    X["aset"] = X["aset"] * 1e9
    X["aset_ent"] = X["aset_ent"] * 1e9
    Z = StandardScaler().fit_transform(np.log1p(X))
    sil = {}
    for kk in (2, 3, 4):
        if kk < len(layak):
            lbl = KMeans(n_clusters=kk, n_init=50, random_state=42).fit_predict(Z)
            sil[kk] = silhouette_score(Z, lbl)
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Z)
    layak = layak.assign(klaster_mentah=km.labels_)
    urut = layak.groupby("klaster_mentah").aset.mean().sort_values(ascending=False).index.tolist()
    layak["klaster"] = layak.klaster_mentah.map({m: i + 1 for i, m in enumerate(urut)})
    pca = PCA(n_components=2, random_state=42).fit(Z)
    xy = pca.transform(Z)
    layak["pc1"], layak["pc2"] = xy[:, 0], xy[:, 1]
    profil = layak.groupby("klaster")[FITUR].mean()
    profil["n"] = layak.groupby("klaster").size()
    profil["anggota"] = layak.reset_index().groupby("klaster").provinsi.apply(lambda s: ", ".join(sorted(s)))
    return dict(data=layak.drop(columns="klaster_mentah"), profil=profil, sil=sil, dikecualikan=dikecualikan,
                varians=pca.explained_variance_ratio_ * 100, k=k)


def temuan(ui, N, P, awal, akhir, prov=JATIM):
    A, S = ui.angka, ui.sg
    out = []
    a0, a1, e0, e1 = N.aset[awal], N.aset[akhir], N.ekuitas[awal], N.ekuitas[akhir]
    out.append(("Aset dan ekuitas",
                f"Total aset {rp(ui, a1)} pada {lab_penuh(akhir)} ({S((a1 / a0 - 1) * 100, 2)}% sejak {lab_penuh(awal)}). "
                f"Ekuitas {S((e1 / e0 - 1) * 100, 2)}% menjadi {rp(ui, e1)}; rasio ekuitas/aset "
                f"{A(N.eq_ratio[awal])}% menjadi {A(N.eq_ratio[akhir])}%."))
    out.append(("Profitabilitas",
                f"SHU tahun berjalan (sebagaimana dilaporkan) berubah dari {rp(ui, N.shu[awal], 2)} ({lab(awal)}) "
                f"menjadi {rp(ui, N.shu[akhir], 2)} ({lab(akhir)}). BOPO {A(N.bopo[awal])}% menjadi "
                f"{A(N.bopo[akhir])}%. Baca catatan kualitas data sebelum menafsirkan."))
    out.append(("Kualitas pinjaman (proksi)",
                f"Penyisihan penghapusan pinjaman terhadap pinjaman kepada masyarakat naik dari "
                f"{A(N.ckpn_pinjaman[awal], 2)}% menjadi {A(N.ckpn_pinjaman[akhir], 2)}%. Beban penyisihan menyerap "
                f"{A(N.ckpn_pend[akhir])}% pendapatan operasional ({A(N.ckpn_pend[awal])}% pada {lab(awal)}). "
                f"Rasio NPL tidak tersedia di data."))
    gp = (N.pinjaman[akhir] / N.pinjaman[awal] - 1) * 100
    gs = (N.simpanan[akhir] / N.simpanan[awal] - 1) * 100
    out.append(("Pinjaman dan simpanan",
                f"Pinjaman yang diberikan {S(gp, 2)}% menjadi {rp(ui, N.pinjaman[akhir])}, simpanan {S(gs, 2)}% "
                f"menjadi {rp(ui, N.simpanan[akhir])}. Pinjaman/simpanan {A(N.ldr[awal])}% menjadi {A(N.ldr[akhir])}%."))
    pa = P[P.bulan == akhir].dropna(subset=["aset"])
    top3 = pa.nlargest(3, "aset")
    besar = pa[pa.aset / pa.aset.sum() >= 0.01]
    rendah = besar.nsmallest(1, "eq_ratio").iloc[0]
    out.append(("Konsentrasi dan ketahanan wilayah",
                f"{', '.join(top3.provinsi)} memegang {A(top3.aset.sum() / pa.aset.sum() * 100)}% aset dan "
                f"{A(top3.entitas.sum() / pa.entitas.sum() * 100)}% LKM. Di antara provinsi berporsi aset di atas 1%, "
                f"rasio ekuitas/aset terendah ada di {rendah.provinsi} ({A(rendah.eq_ratio)}%)."))
    j = pa[pa.provinsi == prov]
    if len(j):
        j = j.iloc[0]
        out.append((f"Posisi {prov}",
                    f"{prov} punya {int(j.entitas)} LKM ({A(j.entitas / pa.entitas.sum() * 100)}% nasional) dengan "
                    f"{A(j.aset / pa.aset.sum() * 100)}% aset dan {A(j.ekuitas / pa.ekuitas.sum() * 100)}% ekuitas. "
                    f"Rasio ekuitas/aset {A(j.eq_ratio)}% (nasional {A(N.eq_ratio[akhir])}%)."))
    return out


def cek_kualitas(ui, N, P, info):
    """Daftar catatan kualitas data, dihitung langsung dari data (bukan ditulis manual)."""
    A = ui.angka
    c = []
    ps = P.groupby("bulan")[["aset", "ekuitas"]].sum(min_count=1)
    sel = max((ps.aset - N.aset).abs().max(), (ps.ekuitas - N.ekuitas).abs().max())
    c.append(f"Jumlah seluruh provinsi cocok dengan Laporan Posisi Keuangan nasional (selisih maksimum aset/ekuitas "
             f"Rp{A(sel, 3)} M)." if sel < 0.05 else
             f"Jumlah provinsi dan Laporan Posisi Keuangan nasional berbeda hingga Rp{A(sel, 2)} M.")
    d1 = (N.pend_op - N.beban_op - N.laba_op).abs()
    c.append(f"Jumlah Pendapatan Operasional dikurangi Jumlah Beban Operasional **tidak sama** dengan Laba/Rugi "
             f"Operasional yang dilaporkan (selisih Rp{A(d1.min(), 1)} - {A(d1.max(), 1)} M per bulan). BOPO di dashboard "
             f"memakai subtotal yang dilaporkan.")
    d2 = (N.shu - N.shu_neraca).abs()
    bln = d2.idxmax()
    c.append(f"SHU tahun berjalan di Laporan Laba Rugi dan di Neraca berbeda paling besar pada {lab_penuh(bln)} "
             f"(Rp{A(N.shu[bln], 2)} M vs Rp{A(N.shu_neraca[bln], 2)} M).")
    c.append(f"Saldo Laba/Rugi Awal Tahun seharusnya tetap sepanjang tahun, tetapi bergerak dari "
             f"Rp{A(N.saldo_awal.min(), 1)} M sampai Rp{A(N.saldo_awal.max(), 1)} M. Artinya cakupan pelapor atau "
             f"nilai historis berubah antar bulan, sehingga SHU antar bulan tidak boleh dijumlahkan.")
    r = N.selisih_liab
    c.append(f"Total liabilitas lebih besar Rp{A(r.min(), 1)} - {A(r.max(), 1)} M dari penjumlahan komponennya "
             f"(simpanan, pinjaman diterima, utang segera dibayar, liabilitas lain). Selisih ini ikut masuk ke "
             f"'Liabilitas lain' pada grafik.")
    kosong = P[P.aset.isna()].groupby("provinsi").bulan.apply(lambda s: ", ".join(lab(b) for b in sorted(s)))
    if len(kosong):
        c.append("Provinsi tanpa data pada bulan tertentu: " + "; ".join(f"{p} ({b})" for p, b in kosong.items()) +
                 ". Provinsi ini dikecualikan dari klaster dan peta bulan terkait.")
    pc = P.sort_values(["provinsi", "bulan"]).assign(
        mom=lambda d: d.groupby("provinsi").aset.pct_change() * 100)
    lompat = pc[(pc.mom.abs() > 25) & (pc.aset > 0)]
    if len(lompat):
        c.append("Lonjakan aset antar bulan lebih dari 25%: " +
                 "; ".join(f"{r.provinsi} {lab(r.bulan)} ({ui.sg(r.mom, 1)}%)" for r in lompat.itertuples()) +
                 ". Perlu dicek apakah akibat perubahan jumlah pelapor.")
    if info.get("rasio_bulan"):
        c.append(f"File 'Rasio Keuangan' LKM hanya berisi periode {', '.join(info['rasio_bulan'])} "
                 f"(bukan 2026), sehingga tidak dipakai; rasio dihitung sendiri dari neraca dan laba rugi. "
                 f"File 'Dana Syirkah Temporer' tidak berisi data.")
    c.append("Rasio dihitung **tertimbang** (jumlah pembilang dibagi jumlah penyebut seluruh LKM), sama dengan "
             "metode pada bagian Dana Pensiun, bukan rata-rata rasio antar LKM.")
    return c


# =====================================================================
# 3. PETA KATEGORI (klaster)
# =====================================================================
def peta_klaster(ui, G, d, warna):
    fig = go.Figure()
    kl = d.set_index("geo").klaster
    for prov in G["daftar"]:
        xs, ys = G["bentuk"][prov]
        if prov in kl.index:
            c = int(kl[prov])
            fc, teks = warna[c], f"<b>{prov}</b><br>Klaster {c}"
        else:
            fc, teks = ui.ABU_PETA, f"<b>{prov}</b><br>Tidak ada LKM / tidak dikelompokkan"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=fc, hoveron="fills",
                                 line=dict(color="white", width=0.6), text=teks, hoverinfo="text", showlegend=False))
    for c, w in warna.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"Klaster {c}",
                                 marker=dict(size=11, color=w, symbol="square")))
    fig.update_xaxes(visible=False, range=[94.8, 141.3])
    fig.update_yaxes(visible=False, range=[-11.3, 6.4], scaleanchor="x", scaleratio=1)
    fig.update_layout(height=350, margin=dict(l=0, r=0, t=6, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ui.ARANG),
                      legend=dict(orientation="h", y=1.02, x=0, title_text=""))
    return fig


# =====================================================================
# 4. KOMPONEN HALAMAN
# =====================================================================
def render_ringkasan(ui, D, bulan, awal, akhir, urutan, prov=JATIM):
    N, P = D["N"], D["P"]
    A, S = ui.angka, ui.sg
    g_aset = (N.aset[bulan] / N.aset[awal] - 1) * 100
    g_eq = (N.ekuitas[bulan] / N.ekuitas[awal] - 1) * 100
    dn = int(N.entitas[bulan] - N.entitas[awal])
    c = st.columns(4)
    with c[0]:
        ui.kpi("Total aset", rp(ui, N.aset[bulan]), f"{S(g_aset, 2)}% sejak {lab_penuh(awal)}",
               ui.arah_delta(g_aset, 0.005), f"LKM konvensional · {lab_penuh(bulan)}")
    with c[1]:
        ui.kpi("Ekuitas", rp(ui, N.ekuitas[bulan]), f"{S(g_eq, 2)}% sejak {lab_penuh(awal)}",
               ui.arah_delta(g_eq, 0.005), f"Rasio ekuitas/aset {A(N.eq_ratio[bulan])}%")
    with c[2]:
        shu = N.shu[bulan]
        ui.kpi("SHU tahun berjalan", rp(ui, shu, 2), f"BOPO {A(N.bopo[bulan])}%",
               "up" if shu > 0 else "down", f"Sebagaimana dilaporkan · {lab_penuh(bulan)}")
    with c[3]:
        ui.kpi("LKM izin aktif", f"{int(N.entitas[bulan])}", f"{dn:+d} sejak {lab_penuh(awal)}" if dn else "Tidak berubah",
               ui.arah_delta(dn), lab_penuh(bulan))

    ui.seksi("Ringkasan analisis")
    st.caption(f"Periode {lab_penuh(awal)} - {lab_penuh(akhir)}, seluruh LKM konvensional. "
               "Semua angka dihitung otomatis dari data.")
    items = temuan(ui, N, P, awal, akhir, prov)
    for mulai in (0, 3):
        baris = items[mulai:mulai + 3]
        if not baris:
            continue
        cols = st.columns(3)
        for col, (i, (jd, isi)) in zip(cols, enumerate(baris, start=mulai + 1)):
            col.markdown(f'<div class="insight"><span class="no">{i}</span><span class="jd">{jd}</span>'
                         f'<p>{isi}</p></div>', unsafe_allow_html=True)
        st.write("")

    top = top_grup(P, akhir, "aset", 5)
    warna = dict(zip(top + ["Lainnya"], ui.WARNA_INSTR[:6]))
    k1, k2 = st.columns([3, 2])
    with k1:
        ui.judul_grafik("Total aset per bulan", "Rp miliar, per provinsi (5 terbesar + lainnya)")
        d = P.assign(grup=np.where(P.provinsi.isin(top), P.provinsi, "Lainnya")) \
            .groupby(["bulan", "grup"], as_index=False).aset.sum(min_count=1)
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="aset", color="grup", color_discrete_map=warna,
                     category_orders={"grup": top + ["Lainnya"]}, labels={"aset": "Rp miliar"})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.1f} M<extra></extra>")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.gaya_grup(ui.rapikan(fig, 340), ".0f", 380, 8))
    with k2:
        ui.judul_grafik("Porsi aset per provinsi", lab_penuh(bulan))
        db = P[P.bulan == bulan].dropna(subset=["aset"])
        tb = db.nlargest(5, "aset").provinsi.tolist()
        s = db.assign(grup=np.where(db.provinsi.isin(tb), db.provinsi, "Lainnya")).groupby("grup").aset.sum()
        s = s.reindex(tb + (["Lainnya"] if "Lainnya" in s.index else []))
        fig = go.Figure(go.Pie(labels=s.index, values=s.values, hole=0.62, sort=False,
                               marker=dict(colors=ui.WARNA_INSTR[:len(s)]), textinfo="percent",
                               hovertemplate="%{label}: Rp%{value:,.1f} M<extra></extra>"))
        fig.add_annotation(text=f"<b>Rp{A(s.sum(), 0)} M</b><br>total aset", showarrow=False,
                           font=dict(size=14, color=ui.ARANG))
        ui.tampil(ui.rapikan(fig, 340))


def render_neraca(ui, D, bulan, awal, urutan):
    N = D["N"]
    A = ui.angka
    bl = list(N.index)
    c1, c2 = st.columns(2)
    with c1:
        ui.judul_grafik("Pertumbuhan neraca", f"Indeks {lab_penuh(awal)} = 100")
        m = {"Aset": "aset", "Liabilitas": "liabilitas", "Ekuitas": "ekuitas",
             "Pinjaman diberikan": "pinjaman", "Simpanan": "simpanan"}
        d = pd.DataFrame({k: N[v] / N[v][awal] * 100 for k, v in m.items()}).reset_index(names="bulan")
        d = d.melt(id_vars="bulan", var_name="pos", value_name="indeks")
        d["periode"] = d.bulan.map(lab)
        fig = px.line(d, x="periode", y="indeks", color="pos", markers=True,
                      color_discrete_map={"Aset": ui.ARANG, "Liabilitas": "#9A9A9A", "Ekuitas": ui.MERAH,
                                          "Pinjaman diberikan": ui.EMAS, "Simpanan": ui.MERAH_MUDA})
        fig.update_yaxes(title_text="Indeks")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 360))
    with c2:
        ui.judul_grafik("Dari total aset ke ekuitas", f"Rp miliar · {lab_penuh(bulan)}")
        v = N.loc[bulan]
        # liabilitas lain = total liabilitas - simpanan - pinjaman diterima (termasuk selisih data sumber)
        nilai = [v.aset, -v.simpanan_n, -v.pinj_diterima_n, -v.liab_lain_total]
        fig = go.Figure(go.Waterfall(
            x=["Total aset", "Simpanan", "Pinjaman diterima", "Liabilitas lain", "Ekuitas"],
            measure=["relative"] * 4 + ["total"], y=nilai + [0],
            text=[A(x, 1) for x in nilai] + [A(v.ekuitas, 1)], textposition="outside", cliponaxis=False,
            increasing=dict(marker=dict(color=ui.ARANG)), decreasing=dict(marker=dict(color=ui.ABU)),
            totals=dict(marker=dict(color=ui.MERAH)), connector=dict(line=dict(color=ui.ABU_MUDA))))
        fig.update_yaxes(title_text="Rp miliar")
        fig.update_xaxes(tickangle=0)
        ui.tampil(ui.rapikan(fig, 360))
        st.caption("Liabilitas lain = total liabilitas dikurangi simpanan dan pinjaman diterima (termasuk utang segera "
                   "dibayar dan selisih data sumber).")

    c3, c4 = st.columns(2)
    with c3:
        ui.judul_grafik("Struktur aset", "Persen dari total aset")
        d = pd.DataFrame({
            "Pinjaman (neto)": N.pinjaman_neto, "Penempatan dana": N.penempatan_bank, "Kas": N.kas,
            "Aset tetap (neto)": N.ati + N.akum_ati})
        d["Lainnya"] = N.aset - d.sum(axis=1)
        d = d.reset_index(names="bulan").melt(id_vars="bulan", var_name="pos", value_name="nilai")
        d["nilai"] = d.nilai / d.groupby("bulan").nilai.transform("sum") * 100
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="nilai", color="pos",
                     color_discrete_sequence=[ui.MERAH, ui.ARANG, ui.EMAS, "#9A9A9A", ui.ABU_MUDA],
                     labels={"nilai": "%"})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        fig.update_yaxes(title_text="%")
        ui.tampil(ui.gaya_grup(ui.rapikan(fig, 340), ".1f", 380, 8))
    with c4:
        ui.judul_grafik("Struktur pendanaan", "Persen dari total liabilitas + ekuitas")
        d = pd.DataFrame({"Simpanan": N.simpanan_n, "Pinjaman diterima": N.pinj_diterima_n,
                          "Liabilitas lain": N.liab_lain_total,
                          "Ekuitas": N.ekuitas})
        d = d.reset_index(names="bulan").melt(id_vars="bulan", var_name="pos", value_name="nilai")
        d["nilai"] = d.nilai / d.groupby("bulan").nilai.transform("sum") * 100
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="nilai", color="pos",
                     color_discrete_sequence=[ui.ARANG, "#9A9A9A", ui.ABU_MUDA, ui.MERAH], labels={"nilai": "%"})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        fig.update_yaxes(title_text="%")
        ui.tampil(ui.gaya_grup(ui.rapikan(fig, 340), ".1f", 380, 8))

    ui.judul_grafik("Komponen ekuitas", "Rp miliar · saldo laba/rugi negatif = akumulasi kerugian")
    d = pd.DataFrame({"Modal": N.modal, "Cadangan": N.cadangan, "Saldo laba/(rugi)": N.saldo_laba})
    d = d.reset_index(names="bulan").melt(id_vars="bulan", var_name="pos", value_name="nilai")
    d["periode"] = d.bulan.map(lab)
    fig = px.bar(d, x="periode", y="nilai", color="pos", barmode="group", labels={"nilai": "Rp miliar"},
                 color_discrete_map={"Modal": ui.ARANG, "Cadangan": ui.EMAS, "Saldo laba/(rugi)": ui.MERAH})
    fig.add_trace(go.Scatter(x=[lab(b) for b in bl], y=N.ekuitas.values, mode="lines+markers", name="Jumlah ekuitas",
                             line=dict(color=ui.MERAH_TUA, dash="dash")))
    fig.update_xaxes(categoryorder="array", categoryarray=urutan)
    ui.tampil(ui.rapikan(fig, 340))
    v = N.loc[bulan]
    st.caption(f"Pada {lab_penuh(bulan)}, akumulasi kerugian sebesar {rp(ui, -v.saldo_laba)} setara "
               f"{A(-v.saldo_laba / v.modal * 100)}% dari modal. Komponen ini tidak persis menjumlah ke total "
               f"ekuitas pada data sumber.")


def render_kinerja(ui, D, bulan, urutan):
    N, P, info = D["N"], D["P"], D["info"]
    xs = [lab(b) for b in N.index]
    ui.judul_grafik("Pendapatan, beban operasional, dan SHU", "Rp miliar · nilai pelaporan per bulan")
    fig = go.Figure()
    fig.add_bar(x=xs, y=N.pend_op, name="Pendapatan operasional", marker_color=ui.ARANG)
    fig.add_bar(x=xs, y=N.beban_op, name="Beban operasional", marker_color="#9A9A9A")
    fig.add_trace(go.Scatter(x=xs, y=N.shu, name="SHU tahun berjalan", mode="lines+markers",
                             line=dict(color=ui.MERAH, width=3)))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Rp miliar", zeroline=True, zerolinecolor=ui.ARANG)
    fig.update_xaxes(categoryorder="array", categoryarray=urutan)
    ui.tampil(ui.rapikan(fig, 360))

    c1, c2 = st.columns(2)
    with c1:
        ui.judul_grafik("BOPO", "Beban operasional / pendapatan operasional (%) · di atas 100% = rugi operasional")
        fig = go.Figure(go.Scatter(x=xs, y=N.bopo, mode="lines+markers+text", text=[f"{v:.1f}" for v in N.bopo],
                                   textposition="top center", line=dict(color=ui.MERAH, width=3), name="BOPO"))
        fig.add_hline(y=100, line_dash="dash", line_color=ui.ABU)
        fig.update_yaxes(title_text="%", range=[min(N.bopo.min() - 10, 70), N.bopo.max() + 12])
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 330))
    with c2:
        ui.judul_grafik("Beban risiko kredit (proksi)", "Persen · NPL tidak tersedia di data")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=N.ckpn_pinjaman, mode="lines+markers", name="Penyisihan / pinjaman",
                                 line=dict(color=ui.MERAH, width=3)))
        fig.add_trace(go.Scatter(x=xs, y=N.ckpn_pend, mode="lines+markers", name="Beban penyisihan / pendapatan",
                                 line=dict(color=ui.ARANG, dash="dash")))
        fig.update_yaxes(title_text="%")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 330))

    c3, c4 = st.columns(2)
    with c3:
        ui.judul_grafik("Struktur beban operasional", "Rp miliar · komponen utama")
        d = pd.DataFrame({"Tenaga kerja": N.beban_tk, "Penyisihan pinjaman": N.beban_ckpn,
                          "Bunga": N.beban_bunga, "Penyusutan & amortisasi": N.beban_susut + N.beban_amort,
                          "Operasional lain": N.beban_lain})
        d = d.reset_index(names="bulan").melt(id_vars="bulan", var_name="pos", value_name="nilai")
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="nilai", color="pos", labels={"nilai": "Rp miliar"},
                     color_discrete_sequence=[ui.ARANG, ui.MERAH, ui.EMAS, "#9A9A9A", ui.MERAH_MUDA])
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.1f} M<extra></extra>")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.gaya_grup(ui.rapikan(fig, 340), ".1f", 380, 8))
    with c4:
        ui.judul_grafik("SHU terhadap aset dan ekuitas", "Persen · tahun berjalan, belum disetahunkan")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=N.roa, mode="lines+markers", name="SHU / aset (proksi ROA)",
                                 line=dict(color=ui.MERAH, width=3)))
        fig.add_trace(go.Scatter(x=xs, y=N.roe, mode="lines+markers", name="SHU / ekuitas (proksi ROE)",
                                 line=dict(color=ui.ARANG, dash="dash")))
        fig.update_yaxes(title_text="%", zeroline=True, zerolinecolor=ui.ARANG)
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 340))

    with st.expander("Catatan metodologi dan kualitas data (dihitung otomatis)"):
        pn = D.get("penuh", D)                 # catatan kualitas selalu atas seluruh bulan, bukan hanya yang dicentang
        st.markdown("\n".join(f"- {t}" for t in cek_kualitas(ui, pn["N"], pn["P"], info)))


def render_wilayah(ui, D, bulan, awal, urutan, G, prov=JATIM):
    P = D["P"]
    A = ui.angka
    d = P[P.bulan == bulan].copy()
    a0 = P[P.bulan == awal].set_index("provinsi").aset
    d["tumbuh"] = (d.set_index("provinsi").aset / a0.replace(0, np.nan) - 1).mul(100).reindex(d.provinsi).values
    d["geo"] = d.provinsi.map(geo_nama)

    ui.judul_grafik("Peta sebaran LKM per provinsi", lab_penuh(bulan))
    indikator = st.selectbox("Indikator peta", [
        "Total aset (skala log)", "Jumlah LKM", "Aset per LKM (skala log)", "Rasio ekuitas/aset",
        "Rasio pinjaman/simpanan (skala log)", "Pertumbuhan aset sejak awal periode"],
        label_visibility="collapsed", key="lkm_indikator_peta")
    cfg = {
        "Total aset (skala log)": dict(kolom="aset", satuan="Total aset (Rp M)", log=True, ticks=[0.5, 1, 10, 100, 300]),
        "Jumlah LKM": dict(kolom="entitas", satuan="LKM", log=True, ticks=[1, 2, 5, 10, 20, 50], desimal=0),
        "Aset per LKM (skala log)": dict(kolom="aset_ent", satuan="Aset/LKM (Rp M)", log=True,
                                         ticks=[0.5, 1, 2, 5, 10]),
        "Rasio ekuitas/aset": dict(kolom="eq_ratio", satuan="Ekuitas/aset (%)"),
        "Rasio pinjaman/simpanan (skala log)": dict(kolom="ldr", satuan="Pinjaman/simpanan (%)", log=True,
                                                    ticks=[100, 200, 400, 600], desimal=0),
        "Pertumbuhan aset sejak awal periode": dict(kolom="tumbuh", satuan="Pertumbuhan (%)",
                                                    skala=ui.SKALA_DIV, simetris=True),
    }[indikator]
    if G is None:
        st.warning("Peta tidak dapat dimuat (tidak ada internet dan file assets/indonesia-prov.geojson tidak ada).")
    else:
        dm = d.assign(provinsi=d.geo, n_entitas=d.entitas.fillna(0))
        fig = ui.peta_warna(G, dm, cfg.pop("kolom"), cfg.pop("satuan"), **cfg)
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=6, b=0), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ui.ARANG), separators=",.",
                          hoverlabel=dict(bgcolor="white", font_size=12))
        ui.tampil(fig)
        st.caption("Provinsi abu-abu tidak memiliki LKM pada data (atau tidak melapor pada bulan ini). LKM hanya ada di "
                   "13 provinsi. Pada provinsi dengan 1-2 LKM, rasio mudah ekstrem; lihat jumlah LKM di tooltip.")

    c1, c2 = st.columns(2)
    with c1:
        ui.judul_grafik("Total aset per provinsi", f"Rp miliar · {lab_penuh(bulan)}")
        t = d.dropna(subset=["aset"]).sort_values("aset")
        fig = go.Figure(go.Bar(x=t.aset, y=t.provinsi, orientation="h",
                               marker_color=[ui.MERAH if p == prov else "#8A8A8A" for p in t.provinsi],
                               text=[A(x, 1) for x in t.aset], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: Rp%{x:,.1f} M<extra></extra>"))
        fig.update_xaxes(showgrid=True, gridcolor="#EFE9E9", range=[0, t.aset.max() * 1.18])
        ui.tampil(ui.rapikan(fig, 400))
        st.caption(f"{prov} (provinsi sorotan) ditandai warna merah.")
    with c2:
        ui.judul_grafik("Konsentrasi menurut provinsi", "Porsi LKM, aset, dan ekuitas (%)")
        db = d.dropna(subset=["aset"])
        tb = db.nlargest(4, "aset").provinsi.tolist()
        g = db.assign(grup=np.where(db.provinsi.isin(tb), db.provinsi, "Lainnya")).groupby("grup")[
            ["entitas", "aset", "ekuitas"]].sum()
        g = (g / g.sum() * 100).reindex(tb + ["Lainnya"])
        g.columns = ["Porsi LKM", "Porsi aset", "Porsi ekuitas"]
        m = g.reset_index().melt(id_vars="grup")
        fig = px.bar(m, x="grup", y="value", color="variable", barmode="group", text="value",
                     color_discrete_map={"Porsi LKM": "#9A9A9A", "Porsi aset": ui.ARANG, "Porsi ekuitas": ui.MERAH},
                     labels={"value": "%", "grup": ""})
        fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
        ui.tampil(ui.rapikan(fig, 400))
        terbanyak = db.nlargest(1, "entitas").iloc[0]
        sp = db[db.provinsi == prov]
        kal = f"{terbanyak.provinsi} memiliki LKM terbanyak ({int(terbanyak.entitas)}). "
        if len(sp):
            sp = sp.iloc[0]
            kal += (f"{prov}: porsi LKM {A(sp.entitas / db.entitas.sum() * 100)}%, aset "
                    f"{A(sp.aset / db.aset.sum() * 100)}%, ekuitas {A(sp.ekuitas / db.ekuitas.sum() * 100)}%.")
        st.caption(kal)

    ui.judul_grafik("Rasio ekuitas terhadap aset per provinsi", "Persen · makin rendah makin tipis penyangga modal")
    hm = P.pivot(index="provinsi", columns="bulan", values="eq_ratio")
    hm = hm.loc[hm.mean(axis=1).sort_values().index]
    fig = px.imshow(hm.values, x=[lab(b) for b in hm.columns], y=hm.index, aspect="auto", text_auto=".0f",
                    color_continuous_scale=ui.SKALA_URUT, labels=dict(color="%"))
    fig.update_xaxes(side="top")
    ui.tampil(ui.rapikan(fig, 420))

    with st.expander("Tabel indikator per provinsi"):
        tb = d.sort_values("aset", ascending=False)[["provinsi", "entitas", "aset", "ekuitas", "eq_ratio", "ldr",
                                                      "aset_ent", "tumbuh"]]
        tb.columns = ["Provinsi", "LKM", "Aset (Rp M)", "Ekuitas (Rp M)", "Ekuitas/Aset (%)", "Pinjaman/Simpanan (%)",
                      "Aset per LKM (Rp M)", "Pertumbuhan aset (%)"]
        tabel(tb.round(2))


def render_klaster(ui, D, akhir, G):
    P = D["P"]
    A = ui.angka
    hasil = hitung_klaster(P, akhir)
    data, profil, sil, k = hasil["data"], hasil["profil"], hasil["sil"], hasil["k"]
    warna = {1: ui.MERAH, 2: "#4A4A4A", 3: ui.EMAS, 4: ui.MERAH_MUDA}

    ui.seksi("Klaster provinsi (K-Means)")
    st.caption(f"Data {lab_penuh(akhir)} · {len(data)} provinsi · fitur: {', '.join(LABEL_FITUR[f] for f in FITUR)} · "
               f"transformasi log1p lalu StandardScaler · k = {k}. Klaster diurutkan dari rata-rata aset terbesar. "
               f"Analisis ini memakai bulan terakhir dan tidak mengikuti filter bulan.")
    if hasil["dikecualikan"]:
        st.info("Dikecualikan dari klaster: " + "; ".join(f"**{p}** ({a})" for p, a in hasil["dikecualikan"].items()))

    c1, c2 = st.columns([1, 1])
    with c1:
        ui.judul_grafik("Uji jumlah klaster (Silhouette)", "Makin tinggi makin terpisah; k = 3 adalah pilihan tim")
        s = pd.Series(sil)
        fig = go.Figure(go.Bar(x=[f"k = {i}" for i in s.index], y=s.values,
                               marker_color=[ui.MERAH if i == k else "#9A9A9A" for i in s.index],
                               text=[f"{v:.3f}" for v in s.values], textposition="outside", cliponaxis=False))
        fig.update_yaxes(range=[0, max(0.6, s.max() * 1.25)], title_text="Silhouette")
        ui.tampil(ui.rapikan(fig, 330))
        terbaik = int(s.idxmax())
        if terbaik == k:
            st.caption(f"Silhouette tertinggi pada k = {k} ({A(s[k], 3)}).")
        else:
            st.caption(f"Silhouette tertinggi justru pada k = {terbaik} ({A(s[terbaik], 3)}), sedangkan k = {k} "
                       f"{A(s[k], 3)}. Dengan {len(data)} provinsi dan nilai di bawah 0,5, struktur klaster tergolong "
                       f"lemah; k = {k} dipertahankan karena lebih mudah ditafsirkan, bukan karena terbukti terbaik.")
    with c2:
        ui.judul_grafik("Sebaran provinsi pada dua komponen utama (PCA)",
                        f"Menjelaskan {A(hasil['varians'].sum())}% ragam data")
        d = data.reset_index()
        d["Klaster"] = "Klaster " + d.klaster.astype(str)
        fig = px.scatter(d, x="pc1", y="pc2", color="Klaster", text="provinsi",
                         color_discrete_map={f"Klaster {c}": w for c, w in warna.items()},
                         category_orders={"Klaster": [f"Klaster {i}" for i in range(1, k + 1)]},
                         labels={"pc1": f"PC1 ({hasil['varians'][0]:.0f}%)", "pc2": f"PC2 ({hasil['varians'][1]:.0f}%)"})
        fig.update_traces(textposition="top center", marker=dict(size=13, line=dict(width=1, color="white")))
        fig.update_xaxes(showgrid=True, gridcolor="#EFE9E9", zeroline=False)
        fig.update_yaxes(zeroline=False)
        ui.tampil(ui.rapikan(fig, 330))

    c3, c4 = st.columns([1, 1])
    with c3:
        ui.judul_grafik("Peta klaster", lab_penuh(akhir))
        if G is None:
            st.warning("Peta tidak dapat dimuat.")
        else:
            dm = data.reset_index()
            dm["geo"] = dm.provinsi.map(geo_nama)
            ui.tampil(peta_klaster(ui, G, dm, {c: warna[c] for c in sorted(dm.klaster.unique())}))
    with c4:
        ui.judul_grafik("Profil rata-rata tiap klaster", "Nilai asli (bukan terstandarisasi)")
        tb = profil.reset_index()
        tb["Klaster"] = "Klaster " + tb.klaster.astype(str)
        tb = tb[["Klaster", "n"] + FITUR + ["anggota"]]
        tb.columns = ["Klaster", "Provinsi"] + [LABEL_FITUR[f] for f in FITUR] + ["Anggota"]
        for c in tb.columns[2:6]:
            tb[c] = tb[c].round(1)
        tabel(tb)

    ui.judul_grafik("Ciri tiap klaster", "Dibandingkan dengan klaster lain (otomatis)")
    for c in profil.index:
        r = profil.loc[c]
        ciri = []
        for f in FITUR:
            if profil[f].nunique() > 1:
                if r[f] == profil[f].max():
                    ciri.append(f"{LABEL_FITUR[f]} tertinggi")
                elif r[f] == profil[f].min():
                    ciri.append(f"{LABEL_FITUR[f]} terendah")
        st.markdown(f"- **Klaster {c}** ({int(r.n)} provinsi: {r.anggota}): " +
                    (", ".join(ciri) if ciri else "profil menengah") +
                    f". Rata-rata aset {rp(ui, r.aset)}, ekuitas/aset {A(r.eq_ratio)}%, pinjaman/simpanan "
                    f"{A(r.ldr, 0)}%, aset per LKM {rp(ui, r.aset_ent, 2)}.")
    with st.expander("Keterbatasan analisis klaster"):
        st.markdown(
            f"- Jumlah observasi hanya {len(data)} provinsi, sehingga klaster sensitif terhadap satu provinsi "
            f"(satu LKM besar dapat menggeser hasil).\n"
            "- Beberapa provinsi hanya memiliki 1 LKM; profilnya adalah profil satu lembaga, bukan provinsi.\n"
            "- Fitur dipilih mewakili ukuran, ketahanan modal, intermediasi, dan skala per LKM. Rasio NPL tidak "
            "tersedia.\n"
            "- Klaster menggambarkan kemiripan profil neraca, bukan peringkat kesehatan.")


def render_provinsi(ui, D, bulan, awal, urutan, prov=JATIM):
    P, N = D["P"], D["N"]
    A, S = ui.angka, ui.sg
    NP = nasional(P).set_index("bulan")
    J = P[P.provinsi == prov].set_index("bulan")
    kosong = [lab_penuh(m) for m in dict.fromkeys([bulan, awal]) if m not in J.index or pd.isna(J.aset.get(m))]
    if J.empty or kosong:
        st.warning(f"{prov} tidak memiliki data pada {' dan '.join(kosong) or 'periode ini'}. "
                   f"Pilih bulan atau provinsi lain di sidebar.")
        return
    pa = P[P.bulan == bulan].dropna(subset=["aset"])
    j, n = J.loc[bulan], NP.loc[bulan]
    g_j = (J.aset[bulan] / J.aset[awal] - 1) * 100
    c = st.columns(4)
    with c[0]:
        ui.kpi(f"Aset LKM {prov}", rp(ui, j.aset), f"{A(j.aset / n.aset * 100)}% dari total nasional",
               "flat", lab_penuh(bulan))
    with c[1]:
        ui.kpi(f"LKM di {prov}", f"{int(j.entitas)}", f"{A(j.entitas / n.entitas * 100)}% dari {int(n.entitas)} LKM",
               "flat", f"Peringkat {int(pa.entitas.rank(ascending=False)[pa.provinsi == prov].iloc[0])} menurut jumlah LKM")
    with c[2]:
        sel = j.eq_ratio - n.eq_ratio
        ui.kpi("Rasio ekuitas/aset", f"{A(j.eq_ratio)}%", f"{S(sel)} poin vs nasional ({A(n.eq_ratio)}%)",
               ui.arah_delta(sel, 0.05), "Penyangga modal")
    with c[3]:
        ui.kpi("Pertumbuhan aset", f"{S(g_j, 2)}%", f"Nasional {S((n.aset / NP.aset[awal] - 1) * 100, 2)}%",
               ui.arah_delta(g_j, 0.005), f"Sejak {lab_penuh(awal)}")
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        ui.judul_grafik(f"Aset, liabilitas, dan ekuitas LKM {prov}", "Rp miliar")
        d = J[["liabilitas", "ekuitas"]].reset_index().melt(id_vars="bulan", var_name="pos", value_name="nilai")
        d["pos"] = d.pos.map({"liabilitas": "Liabilitas", "ekuitas": "Ekuitas"})
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="nilai", color="pos", labels={"nilai": "Rp miliar"},
                     color_discrete_map={"Liabilitas": "#9A9A9A", "Ekuitas": ui.MERAH})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.1f} M<extra></extra>")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.gaya_grup(ui.rapikan(fig, 340), ".1f", 380, 9))
    with c2:
        ui.judul_grafik(f"Rasio ekuitas/aset: {prov} vs pembanding", "Persen")
        pemb = "Jawa Tengah" if prov != "Jawa Tengah" else JATIM          # pembanding = provinsi LKM terbanyak lain
        sp = P[P.provinsi == pemb].set_index("bulan").eq_ratio
        fig = go.Figure()
        for nm, ser, w, dash in [(prov, J.eq_ratio, ui.MERAH, "solid"), ("Nasional", NP.eq_ratio, ui.ARANG, "dash"),
                                 (pemb, sp, "#9A9A9A", "dot")]:
            fig.add_trace(go.Scatter(x=[lab(b) for b in ser.index], y=ser.values, mode="lines+markers", name=nm,
                                     line=dict(color=w, dash=dash, width=3 if nm == prov else 2)))
        fig.update_yaxes(title_text="%")
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 340))

    c3, c4 = st.columns(2)
    with c3:
        ui.judul_grafik(f"Kegiatan usaha {prov}", "Rp miliar · posisi tiap bulan")
        d = J[["pinjaman", "simpanan", "penempatan", "pinj_diterima"]].reset_index().melt(
            id_vars="bulan", var_name="pos", value_name="nilai")
        d["pos"] = d.pos.map({"pinjaman": "Pinjaman diberikan", "simpanan": "Simpanan", "penempatan": "Penempatan dana",
                              "pinj_diterima": "Pinjaman diterima"})
        d["periode"] = d.bulan.map(lab)
        fig = px.bar(d, x="periode", y="nilai", color="pos", barmode="group", labels={"nilai": "Rp miliar"},
                     color_discrete_sequence=[ui.MERAH, ui.ARANG, ui.EMAS, "#9A9A9A"])
        fig.update_xaxes(categoryorder="array", categoryarray=urutan)
        ui.tampil(ui.rapikan(fig, 340))
    with c4:
        ui.judul_grafik("Pinjaman/simpanan dan aset per LKM", f"{prov} vs nasional · {lab_penuh(bulan)}")
        m = pd.DataFrame({"Indikator": ["Pinjaman/simpanan (%)", "Aset per LKM (Rp M)"],
                          prov: [j.ldr, j.aset_ent], "Nasional": [n.ldr, n.aset_ent]}).melt(
            id_vars="Indikator", var_name="Wilayah", value_name="nilai")
        fig = px.bar(m, x="Indikator", y="nilai", color="Wilayah", barmode="group", text="nilai",
                     color_discrete_map={prov: ui.MERAH, "Nasional": "#9A9A9A"}, labels={"nilai": ""})
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
        ui.tampil(ui.rapikan(fig, 340))
        if j.ldr > 100:
            st.caption(f"Pinjaman/simpanan {A(j.ldr, 0)}%: pinjaman melebihi simpanan, jadi sebagian pinjaman dibiayai "
                       f"sumber lain di luar simpanan (mis. modal sendiri).")
        else:
            st.caption(f"Pinjaman/simpanan {A(j.ldr, 0)}%: pinjaman lebih kecil dari simpanan.")

    try:
        pn = D.get("penuh", D)                 # klaster selalu memakai bulan data terakhir
        kl = hitung_klaster(pn["P"], pn["N"].index[-1])["data"]
        if prov in kl.index:
            r = int(kl.loc[prov, "klaster"])
            rekan = ", ".join(sorted(p for p in kl.index[kl.klaster == r] if p != prov)) or "tidak ada"
            st.info(f"Pada analisis klaster {lab_penuh(pn['N'].index[-1])}, {prov} masuk **Klaster {r}** "
                    f"(bersama: {rekan}).")
    except Exception:
        pass


def render_data(ui, D, awal, akhir):
    P, N, info = D["P"], D["N"], D["info"]
    ui.seksi("Data yang digunakan")
    st.caption("Seluruh analisis LKM bersumber dari data publik Portal Data OJK (LKM Konvensional), "
               "diunduh dalam format CSV. Satuan nilai: Rp miliar.")
    c = st.columns(4)
    with c[0]:
        ui.kpi("Periode data", f"{lab_penuh(awal)} - {lab_penuh(akhir)}", catatan=f"{len(N)} bulan")
    with c[1]:
        ui.kpi("Dataset dipakai", "7", catatan="file CSV LKM konvensional")
    with c[2]:
        ui.kpi("Provinsi", f"{P.provinsi.nunique()}", catatan="cakupan wilayah pada data")
    with c[3]:
        ui.kpi("LKM izin aktif", f"{int(N.entitas.iloc[-1])}", catatan=lab_penuh(akhir))

    st.write("")
    ui.judul_grafik("Dataset", "File CSV sumber dan kegunaannya")
    tabel(pd.DataFrame([
        ["Total Aset", "Aset LKM per provinsi per bulan", "Panel provinsi; Wilayah, Klaster, Fokus Provinsi"],
        ["Total Liabilitas", "Liabilitas LKM per provinsi per bulan", "Panel provinsi; Neraca, Fokus Provinsi"],
        ["Total Ekuitas", "Ekuitas LKM per provinsi per bulan", "Panel provinsi; Neraca, Klaster"],
        ["Jumlah Entitas Izin Aktif", "Banyaknya LKM berizin aktif per provinsi", "Wilayah & Entitas, Klaster"],
        ["Kegiatan Usaha", "Penempatan dana, pinjaman diberikan, pinjaman diterima, simpanan per provinsi",
         "Neraca, Wilayah, Klaster"],
        ["Laporan Posisi Keuangan", "Akun neraca nasional (kas, pinjaman, aset, simpanan, modal, dst.)",
         "Neraca & Ekuitas"],
        ["Laporan Laba Rugi", "Akun pendapatan dan beban nasional, SHU", "Kinerja"],
    ], columns=["Dataset", "Isi", "Dipakai pada"]))
    st.caption("Dua tingkat data: tabel provinsi (aset, liabilitas, ekuitas, entitas, kegiatan usaha) dan tabel "
               "nasional (neraca dan laba rugi). Jumlah seluruh provinsi diperiksa cocok dengan neraca nasional "
               "(lihat catatan kualitas data pada tab Kinerja).")

    ui.judul_grafik("Variabel", "Variabel yang dianalisis, beserta definisi dan satuannya")
    tabel(pd.DataFrame([
        ["Total aset", "Seluruh harta LKM", "Rp miliar", "Total Aset / Posisi Keuangan"],
        ["Liabilitas", "Kewajiban LKM (simpanan, pinjaman diterima, dll.)", "Rp miliar", "Total Liabilitas"],
        ["Ekuitas", "Modal milik LKM: modal, cadangan, saldo laba/rugi", "Rp miliar", "Total Ekuitas"],
        ["Jumlah LKM", "Banyaknya LKM berizin aktif", "entitas", "Jumlah Entitas Izin Aktif"],
        ["Pinjaman diberikan", "Pinjaman yang disalurkan ke masyarakat dan LKM lain", "Rp miliar", "Kegiatan Usaha"],
        ["Simpanan", "Simpanan atau tabungan yang dihimpun dari masyarakat", "Rp miliar", "Kegiatan Usaha"],
        ["Penempatan dana", "Dana yang ditempatkan pada bank atau lembaga lain", "Rp miliar", "Kegiatan Usaha"],
        ["Pinjaman diterima", "Pinjaman yang diterima LKM dari pihak lain", "Rp miliar", "Kegiatan Usaha"],
        ["Rasio ekuitas/aset", "Ekuitas dibagi total aset; ukuran kecukupan modal", "%", "Dihitung"],
        ["Pinjaman/simpanan (LDR)", "Pinjaman diberikan dibagi simpanan; seberapa besar simpanan disalurkan", "%", "Dihitung"],
        ["Aset per LKM", "Total aset dibagi jumlah LKM; ukuran skala rata-rata", "Rp miliar", "Dihitung"],
        ["Pendapatan dan beban operasional", "Pendapatan bunga, beban bunga, beban tenaga kerja, penyisihan, dll.",
         "Rp miliar", "Laporan Laba Rugi"],
        ["SHU", "Sisa hasil usaha tahun berjalan (laba)", "Rp miliar", "Laporan Laba Rugi"],
        ["BOPO", "Beban operasional dibagi pendapatan operasional; makin kecil makin efisien", "%", "Dihitung"],
        ["SHU/aset (proksi ROA), SHU/ekuitas (proksi ROE)", "Profitabilitas tahun berjalan, belum disetahunkan",
         "%", "Dihitung"],
        ["Penyisihan pinjaman / pinjaman", "Proksi kualitas pinjaman karena rasio NPL tidak tersedia", "%", "Dihitung"],
    ], columns=["Variabel", "Definisi", "Satuan", "Dataset"]))
    st.caption("Analisis klaster provinsi memakai empat variabel: total aset, rasio ekuitas/aset, pinjaman/simpanan, "
               "dan aset per LKM.")

    ui.seksi("Tampilan data")
    # satu pilihan = satu file sumber, sama dengan tabel Dataset di atas
    P2 = P.copy()
    N2 = N.reset_index(names="bulan")
    def sub(df, kol):
        return df[["provinsi", "bulan"] + list(kol)]
    nama_pk = {"kas": "Kas", "penempatan_bank": "Penempatan pada bank", "pinjaman_neto": "Pinjaman yang diberikan (neto)",
               "pinj_masy": "Pinjaman kepada masyarakat", "pinj_lkm": "Pinjaman kepada LKM lain",
               "cad_pinj": "Cadangan penghapusan pinjaman", "ati": "Aset tetap dan inventaris",
               "akum_ati": "Akumulasi penyusutan", "aset_lain": "Aset lain-lain", "aset": "Jumlah aset",
               "utang_segera": "Kewajiban segera", "simpanan_n": "Simpanan", "tabungan": "Tabungan", "deposito": "Deposito",
               "pinj_diterima_n": "Pinjaman diterima", "liab_lain": "Liabilitas lain-lain", "liabilitas": "Jumlah liabilitas",
               "modal": "Modal", "cadangan": "Cadangan", "saldo_laba": "Saldo laba/(rugi)", "saldo_awal": "Saldo awal",
               "shu_neraca": "SHU tahun berjalan", "ekuitas": "Jumlah ekuitas"}
    nama_lr = {"pend_bunga": "Pendapatan bunga", "pend_lain": "Pendapatan operasional lain", "pend_op": "Jumlah pendapatan operasional",
               "beban_bunga": "Beban bunga", "beban_tk": "Beban tenaga kerja", "beban_susut": "Beban penyusutan",
               "beban_amort": "Beban amortisasi", "beban_ckpn": "Beban penyisihan pinjaman", "beban_lain": "Beban operasional lain",
               "beban_op": "Jumlah beban operasional", "laba_op": "Laba/rugi operasional", "shu": "SHU tahun berjalan"}
    def nas_(df, nm):
        k = [c for c in nm if c in df.columns]
        return df[["bulan"] + k].rename(columns={"bulan": "Bulan", **nm})
    def prov(df, kol, nm):
        d = df[["provinsi", "bulan"] + kol]
        return d.rename(columns={"provinsi": "Provinsi", "bulan": "Bulan", **nm})
    pilihan = {
        "Total Aset": prov(P2, ["aset"], {"aset": "Aset (Rp M)"}),
        "Total Liabilitas": prov(P2, ["liabilitas"], {"liabilitas": "Liabilitas (Rp M)"}),
        "Total Ekuitas": prov(P2, ["ekuitas"], {"ekuitas": "Ekuitas (Rp M)"}),
        "Jumlah Entitas Izin Aktif": prov(P2, ["entitas"], {"entitas": "Jumlah LKM"}),
        "Kegiatan Usaha": prov(P2, ["penempatan", "pinjaman", "pinj_diterima", "simpanan"],
                               {"penempatan": "Penempatan dana (Rp M)", "pinjaman": "Pinjaman diberikan (Rp M)",
                                "pinj_diterima": "Pinjaman diterima (Rp M)", "simpanan": "Simpanan (Rp M)"}),
        "Laporan Posisi Keuangan": nas_(N2, {k: v + " (Rp M)" for k, v in nama_pk.items()}),
        "Laporan Laba Rugi": nas_(N2, {k: v + " (Rp M)" for k, v in nama_lr.items()}),
    }
    nama = st.selectbox("Pilih data yang ingin ditampilkan", list(pilihan), key="lkm_pilih_data")
    df = pilihan[nama].round(3)
    st.caption(f"{len(df):,} baris x {df.shape[1]} kolom".replace(",", "."))
    try:
        st.dataframe(df, hide_index=True, width="stretch", height=380)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, height=380)
    st.download_button("Unduh tabel ini (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{nama}.csv", mime="text/csv", key="lkm_unduh")


# =====================================================================
# 5. TITIK MASUK
# =====================================================================
def filter_sidebar(data_dir, pilih_bulan):
    """Filter LKM untuk sidebar. Dipanggil dari app.py di dalam `with st.sidebar:`.
    `pilih_bulan` = fungsi kotak centang bulan dari app.py.
    Mengembalikan dict(bulan_list, provinsi) atau None bila data LKM tidak dapat dimuat."""
    D = muat_lkm(str(data_dir), _tanda_file(data_dir))
    if "galat" in D:
        return None
    bl = sorted(set(D["P"].bulan) & set(D["N"].index))
    bulan_list = pilih_bulan(bl, "lkm")
    provs = sorted(D["P"].provinsi.unique())
    prov = st.selectbox("Provinsi sorotan LKM", provs, index=provs.index(JATIM) if JATIM in provs else 0,
                        key="lkm_provinsi")
    st.caption("Bulan yang dicentang berlaku untuk seluruh tab LKM kecuali klaster (selalu memakai bulan data "
               "terakhir). Angka kartu memakai bulan terakhir yang dicentang; perubahan dihitung sejak bulan "
               "pertama yang dicentang. Provinsi sorotan dipakai pada temuan, grafik wilayah, dan tab Fokus "
               "Provinsi. Laba rugi dan klaster tetap menampilkan seluruh LKM (datanya hanya nasional / "
               "mencakup semua provinsi).")
    return dict(bulan_list=bulan_list, provinsi=prov)


def render(ui, data_dir="data", filt=None):
    D = muat_lkm(str(data_dir), _tanda_file(data_dir))
    if "galat" in D:
        st.error(D["galat"])
        return
    semua = sorted(set(D["P"].bulan) & set(D["N"].index))
    penuh = dict(P=D["P"][D["P"].bulan.isin(semua)].copy(), N=D["N"].loc[semua], info=D["info"])
    if filt:                                   # filter dari sidebar
        bl, prov = filt["bulan_list"], filt["provinsi"]
    else:                                      # cadangan bila dipanggil tanpa filter sidebar
        bl, prov = semua, JATIM

    ui.seksi("Lembaga Keuangan Mikro (LKM) Konvensional")
    if len(bl) < 2:
        st.warning("Centang minimal dua bulan pada Filter LKM di sidebar.")
        return
    D = dict(P=penuh["P"][penuh["P"].bulan.isin(bl)].copy(), N=penuh["N"].loc[bl], info=D["info"], penuh=penuh)
    awal, akhir = bl[0], bl[-1]
    bulan = akhir                              # angka kartu = bulan terakhir yang dicentang
    urutan = [lab(b) for b in bl]
    G = ui.muat_geo()
    st.caption(f"Bulan ditampilkan: {', '.join(lab_penuh(b) for b in bl)}. Angka kartu = posisi {lab_penuh(akhir)}; "
               f"perubahan dihitung terhadap {lab_penuh(awal)} · provinsi sorotan: {prov} (ubah di sidebar, bagian "
               "Filter LKM). Satuan Rp miliar (M). Sumber: Portal Data OJK.")

    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Ringkasan", "Neraca & Ekuitas", "Kinerja", "Wilayah & Entitas",
                                          "Klaster Provinsi", f"Fokus {prov}", "Data & Variabel"])
    with t1:
        render_ringkasan(ui, D, bulan, awal, akhir, urutan, prov)
    with t2:
        render_neraca(ui, D, bulan, awal, urutan)
    with t3:
        render_kinerja(ui, D, bulan, urutan)
    with t4:
        render_wilayah(ui, D, bulan, awal, urutan, G, prov)
    with t5:
        render_klaster(ui, penuh, semua[-1], G)
    with t6:
        render_provinsi(ui, D, bulan, awal, urutan, prov)
    with t7:
        render_data(ui, D, awal, akhir)
