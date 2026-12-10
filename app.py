"""
Dashboard Dana Pensiun & LKM - OJK Jawa Timur (Karya Kerja Praktik)
Jalankan Kode:  streamlit run app.py
"""
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from plotly.colors import sample_colorscale
from types import SimpleNamespace

import lkm_section          # bagian LKM (file lkm_section.py di folder yang sama dengan app.py)

# =====================================================================
# 0. PENGATURAN
# =====================================================================
DATA_DIR = Path("data")        # folder berisi keempat file CSV
ASET_DIR = Path("assets")      # folder berisi logo & foto
FILE_ASET = {
    "ojk": "ojk-indonesia-logo-png_seeklogo-285338.png",
    "its": "Logo_ITS.png",
    "stat": "logo-statistika-white-border.png",
    "foto": "image__1_.png",
}
GEO_URL = ("https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/"
           "master/indonesia-prov.geojson")
GEO_LOKAL = ASET_DIR / "indonesia-prov.geojson"   # dipakai jika tidak ada internet

JUDUL = "Dashboard Dana Pensiun & Lembaga Keuangan Mikro"
SUBJUDUL = ("Pemantauan portofolio investasi, aset neto, kinerja, dan sebaran entitas dana pensiun "
            "serta LKM berdasarkan Portal Data OJK")
PENYUSUN = ["Yendra Wijayanto (Analisis Dana Pensiun)", "Yizhar Bezaleel Yehuda T (Analisis LKM)"]  
INSTANSI = "Karya Kerja Praktik · OJK Jawa Timur · Institut Teknologi Sepuluh Nopember"

# Nama tampilan jenis dana. Ganti nilainya dengan nama lengkap bila sudah sesuai kamus data portal.
NAMA_JENIS = {"DKPPMP": "DKPPMP", "DKPPIP": "DKPPIP", "DPLK": "DPLK", "Semua": "Semua"}
JENIS_DANA = ["DKPPMP", "DKPPIP", "DPLK"]

# =====================================================================
# 1. PALET WARNA (karakter OJK: merah marun, abu-abu arang, putih)
# =====================================================================
MERAH = "#8C0A1A"
MERAH_TUA = "#5E0010"
MERAH_TERANG = "#C8283A"
MERAH_MUDA = "#E8A09A"
ARANG = "#2F2F2F"
ABU = "#6E6E6E"
ABU_MUDA = "#D9D3D3"
EMAS = "#C9A227"
HIJAU = "#2E7D6B"
LATAR = "#FAF7F7"

WARNA_JENIS = {"DKPPMP": MERAH, "DKPPIP": "#4A4A4A", "DPLK": EMAS, "Semua": "#111111"}
WARNA_INSTR = [MERAH_TUA, MERAH_TERANG, MERAH_MUDA, ARANG, "#9A9A9A", EMAS, ABU_MUDA]
SKALA_URUT = [[0, "#FBEFEF"], [0.25, "#F2C9C9"], [0.5, "#DE8B93"], [0.75, "#B3202E"], [1, MERAH_TUA]]
SKALA_DIV = [[0, MERAH], [0.5, "#F4F0F0"], [1, HIJAU]]

st.set_page_config(page_title="Dashboard Dana Pensiun & LKM | OJK Jawa Timur",
                   page_icon="📊", layout="wide", initial_sidebar_state="expanded")

# =====================================================================
# 2. UTILITAS TAMPILAN
# =====================================================================
BLN = {"01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr", "05": "Mei", "06": "Jun",
       "07": "Jul", "08": "Agu", "09": "Sep", "10": "Okt", "11": "Nov", "12": "Des"}


def label_bulan(b):
    return f"{BLN[b[-2:]]} {b[:4]}"


def pilih_bulan(opsi, prefix):
    """Kotak centang bulan (semua tercentang di awal). Mengembalikan bulan yang dicentang, berurutan.
    Minimal dua bulan agar perubahan antar bulan bisa dihitung; bila kurang, bagian terkait menampilkan peringatan."""
    st.markdown("**Bulan**")
    kolom = st.columns(2)
    pilih = [b for i, b in enumerate(opsi)
             if kolom[i % 2].checkbox(label_bulan(b), value=True, key=f"{prefix}_{b}")]
    if len(pilih) < 2:
        st.warning("Centang minimal dua bulan.")
    return pilih


def label_axis(b):
    """Label sumbu grafik: cukup nama bulan bila seluruh data berada di satu tahun."""
    return BLN[b[-2:]] if TAHUN_TUNGGAL else label_bulan(b)


def angka(x, d=1):
    """Format Indonesia: 1.234,5"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def sg(x, d=1):
    """Angka bertanda format Indonesia: +1,5 / -2,3"""
    x = round(float(x), d)
    return angka(0, d) if x == 0 else ("+" if x > 0 else "-") + angka(abs(x), d)


def cari_aset(nama):
    for folder in (ASET_DIR, Path("."), DATA_DIR):
        p = folder / nama
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def uri_gambar(path, tinggi=None, crop=False, jpeg=False):
    im = Image.open(path)
    if crop:   # buang ruang kosong di sekeliling logo
        rgba = im.convert("RGBA")
        arr = np.array(rgba)
        aktif = ((arr[..., :3].astype(int) < 245).any(axis=2)) & (arr[..., 3] > 10)
        ys, xs = np.where(aktif)
        im = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    if tinggi:
        im = im.resize((max(1, int(im.width * tinggi / im.height)), tinggi), Image.LANCZOS)
    buf = io.BytesIO()
    if jpeg:
        im.convert("RGB").save(buf, "JPEG", quality=85)
        mime = "image/jpeg"
    else:
        im.save(buf, "PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def uri_aset(kunci, **kw):
    p = cari_aset(FILE_ASET[kunci])
    return uri_gambar(str(p), **kw) if p else ""


CSS = """
<style>
.stApp {background:__LATAR__;}
.block-container {padding-top:1.2rem; padding-bottom:2rem; max-width:1320px;}
footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#FFFFFF; border-right:1px solid #EFE7E7;}
h1,h2,h3,h4 {color:__ARANG__;}

.hero {border-radius:18px; overflow:hidden; padding:16px 22px 30px; color:#fff; margin-bottom:18px;
  background:linear-gradient(105deg, rgba(70,0,12,.94) 0%, rgba(125,8,26,.82) 48%, rgba(30,30,30,.55) 100%),
  url("__FOTO__") center 38%/cover no-repeat; box-shadow:0 6px 18px rgba(94,0,16,.25);}
.brandbar {display:flex; align-items:center; justify-content:space-between; background:#fff;
  border-radius:14px; padding:10px 20px; box-shadow:0 2px 8px rgba(0,0,0,.12);}
.brandbar img {height:46px; width:auto; display:block;}
.brand-right {display:flex; align-items:center; gap:16px;}
.brand-sep {width:1px; height:34px; background:#D9D3D3;}
.brand-text {font-size:.72rem; line-height:1.25; color:#4A4A4A; font-weight:600; max-width:150px;}
.hero .eyebrow {margin:30px 0 4px; text-transform:uppercase; letter-spacing:.16em; font-size:.76rem; color:#F2C6C9; font-weight:600;}
.hero h1 {color:#fff; font-size:2.15rem; font-weight:800; margin:0 0 8px; line-height:1.18; padding:0;}
.hero p.sub {font-size:1rem; color:#F3ECEC; max-width:820px; margin:0 0 16px;}
.chips span {display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.32);
  padding:4px 13px; border-radius:999px; font-size:.8rem; margin:0 8px 6px 0; color:#fff;}

.kpi {background:#fff; border-radius:14px; padding:15px 18px 13px; border:1px solid #EFE7E7;
  border-left:5px solid __MERAH__; box-shadow:0 1px 4px rgba(0,0,0,.05); height:100%;}
.kpi .l {font-size:.74rem; color:__ABU__; text-transform:uppercase; letter-spacing:.07em; font-weight:600;}
.kpi .v {font-size:1.85rem; font-weight:800; color:__ARANG__; line-height:1.2; margin:3px 0 2px;}
.kpi .d {font-size:.84rem; font-weight:600;}
.kpi .n {font-size:.76rem; color:__ABU__; margin-top:2px;}
.up {color:__HIJAU__;} .down {color:#B3202E;} .flat {color:__ABU__;}

.judul-grafik {font-weight:700; font-size:1.02rem; color:__ARANG__; margin:6px 0 0;}
.sub-grafik {font-size:.82rem; color:__ABU__; margin:0 0 4px;}
.seksi {font-size:1.25rem; font-weight:800; color:__MERAH__; margin:18px 0 2px; padding-left:10px; border-left:5px solid __MERAH__;}

.insight {min-height:172px; background:#fff; border:1px solid #EFE7E7; border-radius:12px; padding:14px 16px; height:100%;
  box-shadow:0 1px 3px rgba(0,0,0,.04);}
.insight .no {display:inline-block; width:26px; height:26px; line-height:26px; text-align:center; border-radius:50%;
  background:__MERAH__; color:#fff; font-weight:700; font-size:.82rem; margin-right:8px;}
.konteks {background:#fff; border:1px solid #EFE7E7; border-top:4px solid __MERAH__; border-radius:12px;
  padding:16px 20px; height:100%; box-shadow:0 1px 3px rgba(0,0,0,.04);}
.konteks h4 {margin:0 0 6px; color:__MERAH__; font-size:1.05rem; font-weight:800;}
.konteks p {margin:6px 0; font-size:.9rem; color:#3d3d3d; line-height:1.55;}
.konteks ul {margin:4px 0 4px 18px; padding:0; font-size:.88rem; color:#3d3d3d; line-height:1.55;}
.insight .jd {font-weight:700; color:__ARANG__; font-size:.95rem;}
.insight p {margin:8px 0 0; font-size:.88rem; color:#3d3d3d; line-height:1.5;}

button[data-baseweb="tab"] {font-weight:600;}
button[data-baseweb="tab"][aria-selected="true"] {color:__MERAH__;}
div[data-baseweb="tab-highlight"] {background-color:__MERAH__ !important;}

.lkm-box {border:2px dashed #C9B8B8; border-radius:16px; padding:46px 24px; text-align:center;
  background:#fff; color:__ABU__;}
.lkm-box h3 {color:__MERAH__; margin-bottom:6px;}
.foot {margin-top:28px; padding:16px 4px; border-top:1px solid #E6DEDE; color:__ABU__; font-size:.8rem;}
</style>
"""


def pasang_css():
    css = (CSS.replace("__LATAR__", LATAR).replace("__ARANG__", ARANG).replace("__MERAH__", MERAH)
              .replace("__ABU__", ABU).replace("__HIJAU__", HIJAU)
              .replace("__FOTO__", uri_aset("foto", jpeg=True)))
    st.markdown(css, unsafe_allow_html=True)


def hero(periode_teks):
    ojk = uri_aset("ojk", tinggi=120, crop=True)
    its = uri_aset("its", tinggi=120, crop=True)
    stat = uri_aset("stat", tinggi=120, crop=True)
    logos_kanan = ""
    if stat:
        logos_kanan += f'<img src="{stat}" alt="Statistika ITS"/>'
    if its:
        logos_kanan += f'<img src="{its}" alt="ITS"/>'
    kiri = f'<img src="{ojk}" alt="OJK"/>' if ojk else "<b>OJK</b>"
    chips = "".join(f"<span>{c}</span>" for c in
                    [periode_teks, "Sumber: Portal Data OJK", "Dana Pensiun · LKM"])
    html = (f'<div class="hero"><div class="brandbar">{kiri}'
            f'<div class="brand-right">{logos_kanan}<div class="brand-sep"></div>'
            f'<div class="brand-text">Institut Teknologi<br>Sepuluh Nopember</div></div></div>'
            f'<div class="eyebrow">Karya Kerja Praktik · OJK Jawa Timur</div>'
            f'<h1>{JUDUL}</h1><p class="sub">{SUBJUDUL}</p><div class="chips">{chips}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


def kpi(label, nilai, delta=None, arah="flat", catatan=""):
    d = f'<div class="d {arah}">{delta}</div>' if delta else ""
    n = f'<div class="n">{catatan}</div>' if catatan else ""
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{nilai}</div>{d}{n}</div>',
                unsafe_allow_html=True)


def arah_delta(x, ambang=0.0):
    return "up" if x > ambang else ("down" if x < -ambang else "flat")


def judul_grafik(j, s=""):
    st.markdown(f'<div class="judul-grafik">{j}</div><div class="sub-grafik">{s}</div>',
                unsafe_allow_html=True)


def seksi(teks):
    st.markdown(f'<div class="seksi">{teks}</div>', unsafe_allow_html=True)


def rapikan(fig, tinggi=360, periode=False, facet=False):
    fig.update_layout(
        template="plotly_white", height=tinggi, margin=dict(l=8, r=8, t=28, b=8),
        font=dict(family="Segoe UI, Roboto, Helvetica, Arial, sans-serif", size=12, color=ARANG),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        separators=",.", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="white", font_size=12))
    fig.update_xaxes(showgrid=False, linecolor=ABU_MUDA, title_text=None)
    fig.update_yaxes(gridcolor="#EFE9E9", zeroline=False)
    if periode:
        fig.update_xaxes(categoryorder="array", categoryarray=URUTAN_LABEL)
    if facet:   # beri ruang agar legenda tidak menimpa judul panel
        fig.update_layout(margin=dict(l=8, r=8, t=72, b=8), legend=dict(y=1.2))
    return fig


def gaya_grup(fig, fmt=".1f", tinggi=None, ukuran=10):
    """Bar berkelompok (side-by-side) dengan label nilai di atas batang, seperti contoh dari dosen pembimbing."""
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.03, uniformtext=dict(minsize=8, mode="show"))
    fig.update_traces(selector=dict(type="bar"), texttemplate="%{y:" + fmt + "}", textposition="outside",
                      textfont=dict(size=ukuran, color=ARANG), cliponaxis=False,
                      marker_line_color="white", marker_line_width=1)
    if tinggi:
        fig.update_layout(height=tinggi)
    return fig


def tampil(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                       # Streamlit versi lama
        st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# 3. MEMUAT DATA
# =====================================================================
def cari_file(*kata):
    kandidat = []
    for folder in (DATA_DIR, Path(".")):
        if folder.exists():
            for p in folder.glob("*.csv"):
                nama = p.stem.lower().replace("_", " ")
                if "lkm" in nama:          # file LKM (folder data yang sama) dibaca oleh lkm_section.py
                    continue
                if all(k in nama for k in kata):
                    kandidat.append(p)
    if not kandidat:
        st.error(f"File CSV dengan kata kunci {kata} tidak ditemukan di folder '{DATA_DIR}'. "
                 "Pastikan keempat file CSV sudah diletakkan di folder tersebut.")
        st.stop()
    return sorted(kandidat)[-1]


SHORT = {
    "Surat Berharga yang diterbitkan oleh Bank Indonesia": "Surat Berharga BI",
    "Obligasi korporasi yang tercatat di bursa efek di indonesia": "Obligasi Korporasi",
    "Saham yang tercatat di Bursa Efek di Indonesia": "Saham",
    "Sukuk Korporasi yang Tercatat di Bursa Efek di Indonesia": "Sukuk Korporasi",
    "Dana investasi real estat berbentuk kontrak investasi kolektif": "DIRE (KIK)",
    "Dana investasi infrastruktur berbentuk kontrak investasi kolektif": "DINFRA (KIK)",
    "Kontrak opsi dan kontrak berjangka efek yang tercatat di Bursa Efek di Indonesia": "Opsi & Berjangka",
}
KUNCI = {"TOTAL INVESTASI": "Investasi", "TOTAL ASET LANCAR DI LUAR INVESTASI": "Aset Lancar non-Investasi",
         "TOTAL ASET OPERASIONAL": "Aset Operasional", "ASET LAIN-LAIN": "Aset Lain-lain",
         "ASET TERSEDIA": "Aset Tersedia", "TOTAL LIABILITAS": "Liabilitas", "ASET NETO": "Aset Neto"}
LABEL_RASIO = {"ROA": "ROA", "ROI R": "ROI Realisasi", "ROI R+U": "ROI Realisasi+Unrealisasi",
               "Rasio Investasi Terhadap Aset": "Rasio Investasi/Aset"}
NAMA = {"NUSATENGGARA BARAT": "NUSA TENGGARA BARAT", "DI. ACEH": "ACEH",
        "BANGKA BELITUNG": "KEPULAUAN BANGKA BELITUNG"}


def hitung_rasio(d, by):
    """Rasio tertimbang = jumlah pembilang / jumlah penyebut."""
    g = d.groupby(by, as_index=False)[["pemb", "peny"]].sum()
    g["nilai"] = g["pemb"] / g["peny"] * 100
    return g


@st.cache_data(show_spinner="Memuat data...")
def muat_semua():
    # ---- portofolio investasi ----
    po = pd.read_csv(cari_file("portofolio"), usecols=["Bulan", "Industry Code", "Kelompok Total Aset",
                                                       "Nama Baris", "Nilai", "DATI1"])
    po.columns = ["bulan", "jenis", "kel_aset", "instrumen", "nilai", "provinsi"]
    po["nilai_T"] = po["nilai"] / 1e12
    po["provinsi"] = po["provinsi"].fillna("Tidak diketahui")
    po["jenis"] = po["jenis"].str.split(".").str[1]
    po["kode"] = po["instrumen"].str[:2]
    po["instrumen"] = po["instrumen"].str[3:].replace(SHORT)
    po = po[(po.kode != "22") & (po.jenis != "DAPEN")][["bulan", "jenis", "kel_aset", "instrumen", "provinsi", "nilai_T"]]

    # ---- laporan aset neto ----
    an = pd.read_csv(cari_file("aset neto"), usecols=["Bulan", "Industry Code", "Kelompok Total Aset",
                                                      "Nama Baris", "Nilai", "DATI1"])
    an.columns = ["bulan", "jenis", "kel_aset", "baris", "nilai", "provinsi"]
    an["nilai_T"] = an["nilai"] / 1e12
    an["provinsi"] = an["provinsi"].fillna("Tidak diketahui")
    an["jenis"] = an["jenis"].str.split(".").str[1]
    an["baris"] = (an["baris"].str.replace(r"^\d+\.", "", regex=True)
                   .str.replace(r"^-\s*", "", regex=True).str.strip())
    kunci = an[an.baris.isin(KUNCI)].assign(komponen=lambda d: d.baris.map(KUNCI))
    kunci = kunci[["bulan", "jenis", "kel_aset", "provinsi", "komponen", "nilai_T"]]
    piutang = an[an.baris.isin(["Iuran Normal Pemberi Kerja", "Iuran Normal Peserta", "Iuran Sukarela Peserta",
                                "Iuran Tambahan"]) & (an.jenis != "DPLK")][["bulan", "jenis", "baris", "nilai_T"]]

    # ---- rasio keuangan ----
    rs = pd.read_csv(cari_file("rasio"), usecols=["Bulan", "Industry Code", "Kelompok Total Aset", "Nama Baris",
                                                  "Pembilang", "Penyebut", "Nama DATI1"])
    rs.columns = ["bulan", "jenis", "kel_aset", "rasio", "pemb", "peny", "provinsi"]
    rs["jenis"] = rs["jenis"].str.split(".").str[1]
    rs["provinsi"] = rs["provinsi"].fillna("Tidak diketahui")
    rs["rasio"] = rs["rasio"].map(LABEL_RASIO)
    rs = rs[(rs.jenis != "DAPEN") & rs.peny.notna() & (rs.peny != 0)]   # baris DAPEN tidak konsisten
    rs_plus = pd.concat([rs, rs.assign(jenis="Semua")])
    nas = hitung_rasio(rs_plus, ["rasio", "jenis", "bulan"])
    jt = hitung_rasio(rs[rs.provinsi == "JAWA TIMUR"], ["rasio", "bulan"]).assign(wilayah="Jawa Timur")
    na = hitung_rasio(rs, ["rasio", "bulan"]).assign(wilayah="Nasional")
    jt_na = pd.concat([jt, na])

    # ---- entitas ----
    en = pd.read_csv(cari_file("entitas"))
    en.columns = en.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    en = en[["Bulan", "Kelompok Total Aset", "Industry Code", "Jumlah Entitas", "DATI1"]]
    en.columns = ["bulan", "kel_aset", "jenis", "n", "provinsi"]
    en["jenis"] = en["jenis"].str.split(".").str[1]
    en["provinsi"] = en["provinsi"].fillna("Tidak diketahui")

    # ---- tabel provinsi (bulan x jenis x provinsi) untuk peta ----
    neto_p = (kunci[(kunci.komponen == "Aset Neto") & (kunci.provinsi != "Tidak diketahui")]
              .groupby(["bulan", "jenis", "provinsi"]).nilai_T.sum().rename("neto_T"))
    ent_p = (en[en.provinsi != "Tidak diketahui"].groupby(["bulan", "jenis", "provinsi"]).n.sum().rename("n_entitas"))
    P = pd.concat([neto_p, ent_p], axis=1).reset_index()
    semua = P.groupby(["bulan", "provinsi"], as_index=False)[["neto_T", "n_entitas"]].sum().assign(jenis="Semua")
    P = pd.concat([P[P.jenis.isin(JENIS_DANA)], semua])
    rs_p = rs[rs.provinsi != "Tidak diketahui"]
    rp = pd.concat([rs_p, rs_p.assign(jenis="Semua")])
    rp = hitung_rasio(rp, ["bulan", "jenis", "provinsi", "rasio"]).pivot_table(
        index=["bulan", "jenis", "provinsi"], columns="rasio", values="nilai").reset_index()
    P = P.merge(rp, on=["bulan", "jenis", "provinsi"], how="left")
    P["neto_per_entitas_T"] = P["neto_T"] / P["n_entitas"].replace(0, np.nan)
    return dict(po=po, kunci=kunci, piutang=piutang, nas=nas, jt_na=jt_na, en=en, P=P)


@st.cache_data(show_spinner="Memuat peta...")
def muat_geo():
    """Batas provinsi. Digambar sebagai poligon biasa (tanpa CDN), jadi tetap tampil saat offline
    selama file GeoJSON sudah tersimpan di assets/indonesia-prov.geojson."""
    geo = None
    if GEO_LOKAL.exists():
        geo = json.load(open(GEO_LOKAL, encoding="utf-8"))
    else:
        try:
            geo = json.load(urllib.request.urlopen(GEO_URL, timeout=30))
        except Exception:
            return None

    def ringkas(ring):
        r = np.round(np.array(ring), 2)
        r = r[np.r_[True, (np.diff(r, axis=0) != 0).any(axis=1)]]
        return r.tolist() if len(r) >= 4 else None

    bentuk, pusat = {}, {}
    for f in geo["features"]:
        props = f["properties"]
        p = str(props.get("Propinsi", props.get("provinsi", ""))).strip().upper()
        nama = NAMA.get(p, p)
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        luar = [ringkas(poly[0]) for poly in polys]          # hanya cincin luar
        luar = [r for r in luar if r]
        xs, ys, terbesar = [], [], None
        for r in luar:
            arr = np.array(r)
            xs += arr[:, 0].tolist() + [None]
            ys += arr[:, 1].tolist() + [None]
            (x0, y0), (x1, y1) = arr.min(0), arr.max(0)
            luas = (x1 - x0) * (y1 - y0)
            if terbesar is None or luas > terbesar[0]:
                terbesar = (luas, (y0 + y1) / 2, (x0 + x1) / 2)
        bentuk[nama] = (xs, ys)
        pusat[nama] = (terbesar[1], terbesar[2])               # lat, lon
    return dict(daftar=list(bentuk), bentuk=bentuk, pusat=pusat)


# =====================================================================
# 4. FUNGSI ANALISIS (semua berbasis data, tidak ada angka yang ditulis manual)
# =====================================================================
def f_jenis(df, jenis):
    return df if jenis == "Semua" else df[df.jenis == jenis]


def total_komponen(kunci, komponen, bulan, jenis="Semua", provinsi=None):
    d = f_jenis(kunci[(kunci.komponen == komponen) & (kunci.bulan == bulan)], jenis)
    if provinsi:
        d = d[d.provinsi == provinsi]
    return d.nilai_T.sum()


def seri_neto(kunci):
    d = kunci[kunci.komponen == "Aset Neto"].groupby(["bulan", "jenis"], as_index=False).nilai_T.sum()
    tot = d.groupby("bulan", as_index=False).nilai_T.sum().assign(jenis="Semua")
    out = pd.concat([d, tot])
    out["periode"] = out.bulan.map(label_axis)
    return out


def komposisi_instrumen(po, bulan, n_top=6):
    d = po[po.bulan == bulan]
    top = d.groupby("instrumen").nilai_T.sum().nlargest(n_top).index.tolist()
    d = d.assign(grup=np.where(d.instrumen.isin(top), d.instrumen, "Lainnya"))
    k = d.groupby(["jenis", "grup"], as_index=False).nilai_T.sum()
    kt = d.groupby("grup", as_index=False).nilai_T.sum().assign(jenis="Semua")
    k = pd.concat([kt, k])
    k["pct"] = k.nilai_T / k.groupby("jenis").nilai_T.transform("sum") * 100
    urut = top + ["Lainnya"]
    return k, urut


def perubahan_instrumen(po, awal, bulan, jenis):
    d = f_jenis(po, jenis)
    pv = d.pivot_table(index="instrumen", columns="bulan", values="nilai_T", aggfunc="sum").fillna(0)
    pv["selisih"] = pv[bulan] - pv[awal]
    pv = pv[pv[[awal, bulan]].max(axis=1) > 0.05]
    return pv.sort_values("selisih")


def profil_risiko(po):
    """Porsi saham+reksa dana (%) dan HHI per bulan x jenis (termasuk Semua)."""
    base = po.groupby(["bulan", "jenis", "instrumen"], as_index=False).nilai_T.sum()
    semua = po.groupby(["bulan", "instrumen"], as_index=False).nilai_T.sum().assign(jenis="Semua")
    base = pd.concat([base, semua])
    tot = base.groupby(["bulan", "jenis"]).nilai_T.transform("sum")
    base["share"] = base.nilai_T / tot
    pasar = (base[base.instrumen.isin(["Saham", "Reksa Dana"])].groupby(["bulan", "jenis"]).share.sum() * 100)
    hhi = base.groupby(["bulan", "jenis"]).share.apply(lambda s: (s ** 2).sum() * 10000)
    out = pd.concat([pasar.rename("pasar"), hhi.rename("hhi")], axis=1).reset_index()
    out["periode"] = out.bulan.map(label_axis)
    return out


def konsentrasi_kelompok(kunci, en, bulan, jenis):
    neto = f_jenis(kunci[(kunci.komponen == "Aset Neto") & (kunci.bulan == bulan)], jenis)
    ent = f_jenis(en[en.bulan == bulan], jenis)
    a = neto.groupby("kel_aset").nilai_T.sum()
    e = ent.groupby("kel_aset").n.sum()
    df = pd.DataFrame({"Porsi entitas": e / e.sum() * 100, "Porsi aset neto": a / a.sum() * 100,
                       "entitas": e, "neto": a}).fillna(0)
    df.index = [f"Kelompok {i}" for i in df.index]
    return df


def temuan(D, awal, akhir):
    kunci, po, nas, en, P = D["kunci"], D["po"], D["nas"], D["en"], D["P"]
    out = []
    # 1. aset neto
    n1, n0 = total_komponen(kunci, "Aset Neto", akhir), total_komponen(kunci, "Aset Neto", awal)
    g = {j: (total_komponen(kunci, "Aset Neto", akhir, j) / total_komponen(kunci, "Aset Neto", awal, j) - 1) * 100
         for j in JENIS_DANA}
    out.append(("Pertumbuhan aset neto",
                f"Aset neto mencapai Rp{angka(n1)} T pada {label_bulan(akhir)} ({sg((n1 / n0 - 1) * 100, 2)}% sejak "
                f"{label_bulan(awal)}). Pertumbuhan per jenis: " +
                ", ".join(f"{j} {sg(g[j], 2)}%" for j in JENIS_DANA) + "."))
    # 2. pergeseran portofolio
    pv = perubahan_instrumen(po, awal, akhir, "Semua")
    naik, turun = pv.selisih.idxmax(), pv.selisih.idxmin()
    rk = profil_risiko(po)
    r0 = rk[(rk.bulan == awal) & (rk.jenis == "Semua")].pasar.iloc[0]
    r1 = rk[(rk.bulan == akhir) & (rk.jenis == "Semua")].pasar.iloc[0]
    out.append(("Pergeseran portofolio investasi",
                f"Kenaikan terbesar: {naik} ({sg(pv.selisih.max())} T); penurunan terbesar: {turun} "
                f"({sg(pv.selisih.min())} T). Porsi saham + reksa dana berubah dari {angka(r0)}% menjadi "
                f"{angka(r1)}%."))
    # 3. kinerja
    s = nas[(nas.bulan == akhir) & (nas.jenis == "Semua")].set_index("rasio").nilai
    gap = nas[(nas.bulan == akhir) & nas.rasio.isin(["ROI Realisasi", "ROI Realisasi+Unrealisasi"]) &
              nas.jenis.isin(JENIS_DANA)].pivot(index="jenis", columns="rasio", values="nilai")
    gap = gap["ROI Realisasi+Unrealisasi"] - gap["ROI Realisasi"]
    out.append(("Imbal hasil: realisasi vs unrealisasi",
                f"ROI realisasi kumulatif {angka(s['ROI Realisasi'], 2)}%, tetapi setelah memasukkan unrealisasi "
                f"menjadi {angka(s['ROI Realisasi+Unrealisasi'], 2)}%. Selisih terbesar ada di {gap.idxmin()} "
                f"({angka(gap.min(), 2)} poin)."))
    # 4. piutang iuran
    pt = D["piutang"]
    if not pt[pt.jenis == "DKPPMP"].empty:
        a = pt[(pt.jenis == "DKPPMP")].groupby("bulan").nilai_T.sum()
        tb = pt[(pt.jenis == "DKPPMP") & (pt.baris == "Iuran Tambahan") & (pt.bulan == akhir)].nilai_T.sum()
        out.append(("Piutang iuran DKPPMP",
                    f"Piutang iuran naik dari Rp{angka(a[awal], 2)} T menjadi Rp{angka(a[akhir], 2)} T "
                    f"({sg((a[akhir] / a[awal] - 1) * 100, 0)}%), dan {angka(tb / a[akhir] * 100, 0)}% di antaranya adalah "
                    f"Iuran Tambahan."))
    # 5. wilayah & konsentrasi
    pa = P[(P.bulan == akhir) & (P.jenis == "Semua")]
    jak = pa[pa.provinsi == "DKI JAKARTA"].neto_T.sum() / pa.neto_T.sum() * 100
    jt_ = pa[pa.provinsi == "JAWA TIMUR"]
    kk = konsentrasi_kelompok(kunci, en, akhir, "Semua")
    out.append(("Konsentrasi aset dan wilayah",
                f"DKI Jakarta memegang {angka(jak)}% aset neto. Kelompok aset 1 hanya {angka(kk.iloc[0]['Porsi entitas'])}% "
                f"entitas tetapi memegang {angka(kk.iloc[0]['Porsi aset neto'])}% aset neto. Jawa Timur punya "
                f"{int(jt_.n_entitas.sum())} entitas namun hanya {angka(jt_.neto_T.sum() / pa.neto_T.sum() * 100, 2)}% aset."))
    return out


# =====================================================================
# 5. FUNGSI PETA (poligon Scatter: tidak butuh koneksi ke CDN Plotly)
# =====================================================================
ABU_PETA = "#E5E1E1"


def _dasar(fig, G, warna=ABU_PETA):
    for prov in G["daftar"]:
        xs, ys = G["bentuk"][prov]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=warna,
                                 line=dict(color="white", width=0.6), hoverinfo="skip", showlegend=False))


def _atur(fig):
    fig.update_xaxes(visible=False, range=[94.8, 141.3])
    fig.update_yaxes(visible=False, range=[-11.3, 6.4], scaleanchor="x", scaleratio=1)
    return fig


def peta_warna(G, d, kolom, satuan, log=False, ticks=None, skala=SKALA_URUT, simetris=False, desimal=2):
    d = d.assign(**{kolom: d[kolom].replace([np.inf, -np.inf], np.nan)})   # buang nilai tak hingga
    nilai = d.dropna(subset=[kolom]).set_index("provinsi")
    v = nilai[kolom]
    z = np.log10(v.clip(lower=1e-9)) if log else v
    if simetris:
        m = max(abs(z.min()), abs(z.max())) or 1
        lo, hi = -m, m
    else:
        lo, hi = z.min(), z.max()
    fig = go.Figure()
    for prov in G["daftar"]:
        xs, ys = G["bentuk"][prov]
        if prov in v.index:
            t = float(np.clip((z[prov] - lo) / (hi - lo), 0, 1)) if hi > lo else 0.5
            t = t if np.isfinite(t) else 0.5
            warna = sample_colorscale(skala, [t])[0]
            teks = (f"<b>{prov}</b><br>{satuan}: {angka(v[prov], desimal)}"
                    f"<br>Entitas: {int(nilai.loc[prov, 'n_entitas'])}")
        else:
            warna, teks = ABU_PETA, f"<b>{prov}</b><br>Tidak ada data"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=warna,
                                 line=dict(color="white", width=0.6), hoveron="fills", text=teks,
                                 hoverinfo="text", showlegend=False))
    cb = dict(title=satuan, thickness=14, len=0.8)
    if log and ticks:
        cb.update(tickvals=np.log10(ticks).tolist(), ticktext=[angka(t, 2 if t < 1 else 0) for t in ticks])
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(colorscale=skala, cmin=lo, cmax=hi, color=[lo], showscale=True,
                                         colorbar=cb)))
    return _atur(fig)


def peta_gelembung(G, d):
    b = d.dropna(subset=["neto_T"]).copy()
    b["lat"] = b.provinsi.map(lambda p: G["pusat"][p][0])
    b["lon"] = b.provinsi.map(lambda p: G["pusat"][p][1])
    roi = b["ROI Realisasi+Unrealisasi"].fillna(0)
    m = max(abs(roi.min()), abs(roi.max())) or 1
    teks = [f"<b>{p}</b><br>Aset neto: Rp{angka(n, 2)} T<br>Entitas: {int(e)}<br>ROI R+U: {angka(r, 2)}%"
            for p, n, e, r in zip(b.provinsi, b.neto_T, b.n_entitas, roi)]
    fig = go.Figure()
    _dasar(fig, G)
    fig.add_trace(go.Scatter(
        x=b["lon"], y=b["lat"], mode="markers", text=teks, hoverinfo="text", showlegend=False,
        marker=dict(size=b["neto_T"], sizemode="area", sizeref=2 * b["neto_T"].max() / (70 ** 2), sizemin=5,
                    color=roi, colorscale=SKALA_DIV, cmin=-m, cmax=m, showscale=True,
                    colorbar=dict(title="ROI R+U (%)", thickness=14, len=0.8),
                    line=dict(width=0.8, color="white"))))
    return _atur(fig)


# =====================================================================
# 6. KOMPONEN HALAMAN
# =====================================================================
def render_ringkasan(D, bulan, jenis, awal, akhir):
    kunci, nas, en = D["kunci"], D["nas"], D["en"]
    neto, neto0 = total_komponen(kunci, "Aset Neto", bulan, jenis), total_komponen(kunci, "Aset Neto", awal, jenis)
    inv, inv0 = total_komponen(kunci, "Investasi", bulan, jenis), total_komponen(kunci, "Investasi", awal, jenis)
    roi = nas[(nas.bulan == bulan) & (nas.jenis == jenis) & (nas.rasio == "ROI Realisasi+Unrealisasi")].nilai
    roi_r = nas[(nas.bulan == bulan) & (nas.jenis == jenis) & (nas.rasio == "ROI Realisasi")].nilai
    n_ent, n_ent0 = f_jenis(en[en.bulan == bulan], jenis).n.sum(), f_jenis(en[en.bulan == awal], jenis).n.sum()
    c = st.columns(4)
    with c[0]:
        gn = (neto / neto0 - 1) * 100 if neto0 else 0
        kpi("Aset neto", f"Rp{angka(neto)} T", f"{sg(gn, 2)}% sejak {label_bulan(awal)}",
            arah_delta(gn, 0.005), f"{NAMA_JENIS[jenis]} · {label_bulan(bulan)}")
    with c[1]:
        gi = (inv / inv0 - 1) * 100 if inv0 else 0
        kpi("Total investasi", f"Rp{angka(inv)} T", f"{sg(gi, 2)}% sejak {label_bulan(awal)}",
            arah_delta(gi, 0.005), f"{NAMA_JENIS[jenis]} · {label_bulan(bulan)}")
    with c[2]:
        v = roi.iloc[0] if len(roi) else np.nan
        vr = roi_r.iloc[0] if len(roi_r) else np.nan
        kpi("ROI realisasi + unrealisasi", f"{angka(v, 2)}%", f"ROI realisasi {angka(vr, 2)}%",
            "flat", f"Kumulatif tahun berjalan · {label_bulan(bulan)}")
    with c[3]:
        dn = int(n_ent - n_ent0)
        kpi("Entitas izin aktif", f"{int(n_ent)}", f"{dn:+d} sejak {label_bulan(awal)}" if dn else "Tidak berubah",
            arah_delta(dn), f"{NAMA_JENIS[jenis]} · {label_bulan(bulan)}")

    seksi("Ringkasan analisis")
    st.caption(f"Seluruh jenis dana, periode {label_bulan(awal)} - {label_bulan(akhir)}. "
               "Semua angka dihitung otomatis dari data.")
    items = temuan(D, awal, akhir)
    for mulai in (0, 3):
        baris = items[mulai:mulai + 3]
        if not baris:
            continue
        cols = st.columns(3)
        for col, (i, (jd, isi)) in zip(cols, enumerate(baris, start=mulai + 1)):
            col.markdown(f'<div class="insight"><span class="no">{i}</span><span class="jd">{jd}</span>'
                         f'<p>{isi}</p></div>', unsafe_allow_html=True)
        st.write("")

    k1, k2 = st.columns([3, 2])
    with k1:
        judul_grafik("Aset neto per bulan", "Rp triliun, per jenis dana")
        d = seri_neto(kunci)
        d = d[d.jenis.isin(JENIS_DANA)]
        fig = px.bar(d, x="periode", y="nilai_T", color="jenis", color_discrete_map=WARNA_JENIS,
                     labels={"nilai_T": "Rp triliun"})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.1f} T<extra></extra>")
        tampil(gaya_grup(rapikan(fig, 340, periode=True), ".1f", 380, 9))
    with k2:
        judul_grafik("Porsi aset neto per jenis dana", label_bulan(bulan))
        d = kunci[(kunci.komponen == "Aset Neto") & (kunci.bulan == bulan)].groupby("jenis").nilai_T.sum()
        fig = go.Figure(go.Pie(labels=d.index, values=d.values, hole=0.62, sort=False,
                               marker=dict(colors=[WARNA_JENIS[j] for j in d.index]),
                               textinfo="percent", hovertemplate="%{label}: Rp%{value:,.1f} T<extra></extra>"))
        fig.add_annotation(text=f"<b>Rp{angka(d.sum(), 0)} T</b><br>aset neto", showarrow=False,
                           font=dict(size=14, color=ARANG))
        tampil(rapikan(fig, 340))


def render_portofolio(D, bulan, jenis, awal):
    po = D["po"]
    c1, c2 = st.columns([1, 1])
    with c1:
        judul_grafik("Komposisi portofolio per jenis dana", f"Persen dari total investasi · {label_bulan(bulan)}")
        k, urut = komposisi_instrumen(po, bulan)
        fig = px.bar(k, x="jenis", y="pct", color="grup",
                     category_orders={"grup": urut, "jenis": ["Semua", "DKPPMP", "DKPPIP", "DPLK"]},
                     color_discrete_sequence=WARNA_INSTR, labels={"pct": "%"})
        fig.update_traces(hovertemplate="%{x} · %{fullData.name}: %{y:.2f}%<extra></extra>")
        fig.update_yaxes(title_text="%")
        tampil(gaya_grup(rapikan(fig, 360), ".1f", 400, 8))
    with c2:
        judul_grafik("Perubahan nilai per instrumen",
                     f"{label_bulan(awal)} ke {label_bulan(bulan)} · Rp triliun · {NAMA_JENIS[jenis]}")
        pv = perubahan_instrumen(po, awal, bulan, jenis)
        s = pv.selisih
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                               marker_color=np.where(s.values >= 0, HIJAU, MERAH),
                               text=[sg(v) for v in s.values], textposition="outside",
                               cliponaxis=False,
                               hovertemplate="%{y}: %{x:+.2f} T<extra></extra>"))
        fig.update_xaxes(zeroline=True, zerolinecolor=ARANG, showgrid=True, gridcolor="#EFE9E9",
                         range=[min(s.min() * 1.4, -1), max(s.max() * 1.3, 1)])
        fig.update_yaxes(automargin=True)
        tampil(rapikan(fig, 360))

    judul_grafik("Profil risiko portofolio", "Bagaimana komposisi investasi berubah tiap bulan")
    pilih = st.radio("Indikator", ["Porsi saham + reksa dana (%)", "Konsentrasi portofolio (HHI)"],
                     horizontal=True, label_visibility="collapsed")
    rk = profil_risiko(po)
    kolom = "pasar" if pilih.startswith("Porsi") else "hhi"
    fig = px.line(rk, x="periode", y=kolom, color="jenis", markers=True, color_discrete_map=WARNA_JENIS,
                  line_dash="jenis", line_dash_map={"Semua": "dash", "DKPPMP": "solid", "DKPPIP": "solid",
                                                    "DPLK": "solid"})
    fig.update_yaxes(title_text="%" if kolom == "pasar" else "HHI (0 - 10.000)")
    tampil(rapikan(fig, 330, periode=True))
    st.caption("Porsi saham + reksa dana: indikator eksposur ke pasar modal. HHI: indeks konsentrasi; "
               "makin tinggi berarti portofolio makin terpusat pada sedikit instrumen.")


def render_aset_neto(D, bulan, jenis, awal):
    kunci, piutang = D["kunci"], D["piutang"]
    c1, c2 = st.columns(2)
    with c1:
        judul_grafik("Pertumbuhan aset neto", f"Indeks {label_bulan(awal)} = 100")
        d = seri_neto(kunci)
        d["indeks"] = d.groupby("jenis").nilai_T.transform(lambda s: s / s.iloc[0] * 100)
        fig = px.line(d, x="periode", y="indeks", color="jenis", markers=True, color_discrete_map=WARNA_JENIS,
                      line_dash="jenis", line_dash_map={"Semua": "dash", "DKPPMP": "solid", "DKPPIP": "solid",
                                                        "DPLK": "solid"})
        fig.update_yaxes(title_text="Indeks")
        tampil(rapikan(fig, 360, periode=True))
    with c2:
        judul_grafik("Dari aset investasi ke aset neto", f"Rp triliun · {NAMA_JENIS[jenis]} · {label_bulan(bulan)}")
        v = {k: total_komponen(kunci, k, bulan, jenis) for k in
             ["Investasi", "Aset Lancar non-Investasi", "Aset Operasional", "Aset Lain-lain", "Liabilitas", "Aset Neto"]}
        nilai = [v["Investasi"], v["Aset Lancar non-Investasi"], v["Aset Operasional"], v["Aset Lain-lain"],
                 -v["Liabilitas"]]
        fig = go.Figure(go.Waterfall(
            x=["Investasi", "Lancar", "Operasional", "Lain-lain", "Liabilitas", "Aset neto"],
            measure=["relative"] * 5 + ["total"], y=nilai + [0],
            text=[angka(x, 1) for x in nilai + [v["Aset Neto"]]], textposition="outside", cliponaxis=False,
            increasing=dict(marker=dict(color=MERAH)), decreasing=dict(marker=dict(color=ABU)),
            totals=dict(marker=dict(color=ARANG)), connector=dict(line=dict(color=ABU_MUDA))))
        fig.update_yaxes(title_text="Rp triliun")
        fig.update_xaxes(tickangle=0)
        tampil(rapikan(fig, 360))
        st.caption("Lancar = aset lancar di luar investasi. Operasional dan Lain-lain nilainya kecil.")

    judul_grafik("Piutang iuran dana pensiun", "Rp triliun · komponen piutang iuran")
    jns = st.radio("Jenis dana", ["DKPPMP", "DKPPIP"], horizontal=True, label_visibility="collapsed")
    d = piutang[piutang.jenis == jns].groupby(["bulan", "baris"], as_index=False).nilai_T.sum()
    d["periode"] = d.bulan.map(label_axis)
    fig = px.bar(d, x="periode", y="nilai_T", color="baris", labels={"nilai_T": "Rp triliun"},
                 color_discrete_sequence=[MERAH, ARANG, EMAS, MERAH_MUDA],
                 category_orders={"baris": ["Iuran Tambahan", "Iuran Normal Pemberi Kerja", "Iuran Normal Peserta",
                                            "Iuran Sukarela Peserta"]})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.3f} T<extra></extra>")
    tampil(gaya_grup(rapikan(fig, 330, periode=True), ".2f", 380, 9))
    st.caption("Pada DKPPMP, Iuran Tambahan mendominasi piutang iuran. Cek aturan terkait sebelum "
               "menafsirkan penyebab kenaikannya.")


def render_kinerja(D, bulan, awal):
    nas = D["nas"]
    judul_grafik("ROI kumulatif tahun berjalan", "Persen · garis putus-putus = gabungan seluruh jenis dana")
    d = nas[nas.rasio.isin(["ROI Realisasi", "ROI Realisasi+Unrealisasi"])].copy()
    d["periode"] = d.bulan.map(label_axis)
    fig = px.line(d, x="periode", y="nilai", color="jenis", facet_col="rasio", markers=True,
                  color_discrete_map=WARNA_JENIS, line_dash="jenis",
                  line_dash_map={"Semua": "dash", "DKPPMP": "solid", "DKPPIP": "solid", "DPLK": "solid"},
                  category_orders={"rasio": ["ROI Realisasi", "ROI Realisasi+Unrealisasi"]},
                  labels={"nilai": "%"})
    fig.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1]}</b>"))
    fig.update_xaxes(categoryorder="array", categoryarray=URUTAN_LABEL, title_text=None)
    tampil(rapikan(fig, 400, facet=True))

    c1, c2 = st.columns([3, 2])
    with c1:
        judul_grafik("Efek keuntungan/kerugian yang belum terealisasi",
                     f"ROA, ROI realisasi, dan ROI realisasi+unrealisasi · {label_bulan(bulan)}")
        m = nas[(nas.bulan == bulan) & nas.rasio.isin(["ROA", "ROI Realisasi", "ROI Realisasi+Unrealisasi"])]
        fig = px.bar(m, x="jenis", y="nilai", color="rasio", barmode="group", text="nilai",
                     category_orders={"jenis": ["DKPPMP", "DKPPIP", "DPLK", "Semua"],
                                      "rasio": ["ROA", "ROI Realisasi", "ROI Realisasi+Unrealisasi"]},
                     color_discrete_sequence=["#9A9A9A", MERAH, ARANG], labels={"nilai": "%"})
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        tampil(rapikan(fig, 360))
    with c2:
        judul_grafik("Rasio investasi terhadap aset", "Persen · seluruh bulan")
        r = nas[nas.rasio == "Rasio Investasi/Aset"].copy()
        r["periode"] = r.bulan.map(label_axis)
        fig = px.line(r, x="periode", y="nilai", color="jenis", markers=True, color_discrete_map=WARNA_JENIS,
                      line_dash="jenis", line_dash_map={"Semua": "dash", "DKPPMP": "solid", "DKPPIP": "solid",
                                                        "DPLK": "solid"}, labels={"nilai": "%"})
        fig.update_yaxes(range=[94, 100])
        tampil(rapikan(fig, 360, periode=True))
    with st.expander("Catatan metodologi dan kualitas data"):
        st.markdown(
            "- Rasio dihitung **tertimbang** (jumlah pembilang dibagi jumlah penyebut), bukan rata-rata rasio antar baris.\n"
            "- Nilai ROA dan ROI tampak **kumulatif tahun berjalan** (naik tiap bulan) dan belum disetahunkan.\n"
            "- Baris kode `DAPEN` pada file rasio tidak konsisten dengan jumlah ketiga jenis dana, sehingga dibuang; "
            "gabungan (\"Semua\") dihitung dari DKPPMP + DKPPIP + DPLK.\n"
            "- Baris dengan penyebut kosong atau nol dikeluarkan dari perhitungan.\n"
            "- Rasio investasi terhadap aset pada DPLK kelompok aset 2 dan 4 tercatat di atas 100%; perlu "
            "dikonfirmasi ke sumber data.\n"
            "- ROI pada provinsi atau kelompok dengan sedikit entitas mudah ekstrem karena mewakili satu-dua dana.")


def render_wilayah(D, bulan, jenis, awal):
    P, kunci, en = D["P"], D["kunci"], D["en"]
    G = muat_geo()
    judul_grafik("Peta sebaran dana pensiun per provinsi", f"{NAMA_JENIS[jenis]} · {label_bulan(bulan)}")
    c1, c2 = st.columns([2, 1])
    with c1:
        indikator = st.selectbox("Indikator peta", [
            "Aset neto (skala log)", "Jumlah entitas (skala log)", "Rata-rata aset neto per entitas (skala log)",
            "ROI realisasi+unrealisasi", "ROA", "Pertumbuhan aset neto sejak awal periode"],
            label_visibility="collapsed")
    with c2:
        tipe = st.radio("Tipe peta", ["Peta warna", "Peta gelembung"], horizontal=True, label_visibility="collapsed")
    d = P[(P.bulan == bulan) & (P.jenis == jenis)].copy()
    a0 = P[(P.bulan == awal) & (P.jenis == jenis)].set_index("provinsi").neto_T
    d["tumbuh"] = d.provinsi.map((d.set_index("provinsi").neto_T / a0.replace(0, np.nan) - 1) * 100)
    if G is None:
        st.warning("Peta tidak dapat dimuat (tidak ada koneksi internet dan file peta lokal tidak ditemukan). "
                   f"Unduh GeoJSON provinsi dan simpan sebagai '{GEO_LOKAL}'.")
    else:
        if tipe == "Peta gelembung":
            fig = peta_gelembung(G, d)
        else:
            cfg = {
                "Aset neto (skala log)": dict(kolom="neto_T", satuan="Aset neto (Rp T)", log=True,
                                              ticks=[0.01, 0.1, 1, 10, 100]),
                "Jumlah entitas (skala log)": dict(kolom="n_entitas", satuan="Entitas", log=True,
                                                   ticks=[1, 2, 5, 10, 20, 50, 100], desimal=0),
                "Rata-rata aset neto per entitas (skala log)": dict(kolom="neto_per_entitas_T",
                                                                    satuan="Aset neto/entitas (Rp T)", log=True,
                                                                    ticks=[0.01, 0.1, 1, 10]),
                "ROI realisasi+unrealisasi": dict(kolom="ROI Realisasi+Unrealisasi", satuan="ROI R+U (%)",
                                                  skala=SKALA_DIV, simetris=True),
                "ROA": dict(kolom="ROA", satuan="ROA (%)", skala=SKALA_DIV, simetris=True),
                "Pertumbuhan aset neto sejak awal periode": dict(kolom="tumbuh", satuan="Pertumbuhan (%)",
                                                                 skala=SKALA_DIV, simetris=True),
            }[indikator]
            fig = peta_warna(G, d, cfg.pop("kolom"), cfg.pop("satuan"), **cfg)
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=6, b=0), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ARANG), separators=",.",
                          hoverlabel=dict(bgcolor="white", font_size=12))
        tampil(fig)
        st.caption("Provinsi abu-abu tidak memiliki entitas dalam data. Skala log dipakai karena DKI Jakarta jauh "
                   "mendominasi, dan polygon DKI Jakarta sangat kecil, jadi gunakan Peta gelembung untuk melihatnya. Pada "
                   "provinsi dengan sedikit entitas, rasio mudah ekstrem (lihat jumlah entitas di tooltip).")

    c1, c2 = st.columns(2)
    with c1:
        judul_grafik("10 provinsi dengan aset neto terbesar", f"Rp triliun · {label_bulan(bulan)}")
        tanpa_jkt = st.toggle("Tanpa DKI Jakarta", value=False)
        t = d.dropna(subset=["neto_T"]).sort_values("neto_T", ascending=False)
        if tanpa_jkt:
            t = t[t.provinsi != "DKI JAKARTA"]
        t = t.head(10).sort_values("neto_T")
        fig = go.Figure(go.Bar(x=t.neto_T, y=t.provinsi, orientation="h",
                               marker_color=[MERAH if p == "JAWA TIMUR" else "#8A8A8A" for p in t.provinsi],
                               text=[angka(x, 1) for x in t.neto_T], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: Rp%{x:,.2f} T<extra></extra>"))
        fig.update_xaxes(showgrid=True, gridcolor="#EFE9E9", range=[0, t.neto_T.max() * 1.2])
        tampil(rapikan(fig, 380))
        st.caption("Jawa Timur ditandai warna merah.")
    with c2:
        judul_grafik("Konsentrasi menurut kelompok total aset", "Porsi entitas dibandingkan porsi aset neto (%)")
        st.write("")
        st.write("")
        kk = konsentrasi_kelompok(kunci, en, bulan, jenis)
        m = kk[["Porsi entitas", "Porsi aset neto"]].reset_index().melt(id_vars="index")
        fig = px.bar(m, x="index", y="value", color="variable", barmode="group", text="value",
                     color_discrete_map={"Porsi entitas": "#9A9A9A", "Porsi aset neto": MERAH},
                     labels={"value": "%", "index": ""})
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        tampil(rapikan(fig, 380))
        st.caption("Kelompok 1 = entitas dengan aset terbesar. Sedikit entitas besar menguasai sebagian besar aset.")


def render_jatim(D, bulan, awal):
    kunci, P, nas, jt_na, po, en = D["kunci"], D["P"], D["nas"], D["jt_na"], D["po"], D["en"]
    pa = P[(P.bulan == bulan) & (P.jenis == "Semua")]
    jt = pa[pa.provinsi == "JAWA TIMUR"]
    neto_jt, neto_na = jt.neto_T.sum(), pa.neto_T.sum()
    n_jt, n_na = jt.n_entitas.sum(), pa.n_entitas.sum()
    avg_jt, avg_na = neto_jt / n_jt, neto_na / n_na
    r = jt_na[(jt_na.bulan == bulan) & (jt_na.rasio == "ROI Realisasi+Unrealisasi")].set_index("wilayah").nilai
    jenis_jt = en[(en.bulan == bulan) & (en.provinsi == "JAWA TIMUR")].groupby("jenis").n.sum()
    c = st.columns(4)
    with c[0]:
        kpi("Aset neto Jawa Timur", f"Rp{angka(neto_jt, 2)} T", f"{angka(neto_jt / neto_na * 100, 2)}% dari total nasional", "flat", label_bulan(bulan))
    with c[1]:
        kpi("Entitas di Jawa Timur", f"{int(n_jt)}", " · ".join(f"{j} {int(n)}" for j, n in jenis_jt.items()),
            "flat", "Tidak ada DPLK" if "DPLK" not in jenis_jt.index else "")
    with c[2]:
        kpi("Aset neto per entitas", f"Rp{angka(avg_jt, 2)} T", f"Nasional Rp{angka(avg_na, 2)} T", "flat",
            "Rata-rata per entitas")
    with c[3]:
        sel = r["Jawa Timur"] - r["Nasional"]
        kpi("ROI realisasi+unrealisasi", f"{angka(r['Jawa Timur'], 2)}%",
            f"{sg(sel, 2)} poin vs nasional ({angka(r['Nasional'], 2)}%)", arah_delta(sel, 0.005),
            "Kumulatif tahun berjalan")
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        judul_grafik("Aset neto dana pensiun di Jawa Timur", "Rp triliun, per jenis dana")
        d = (kunci[(kunci.komponen == "Aset Neto") & (kunci.provinsi == "JAWA TIMUR")]
             .groupby(["bulan", "jenis"], as_index=False).nilai_T.sum())
        d["periode"] = d.bulan.map(label_axis)
        fig = px.bar(d, x="periode", y="nilai_T", color="jenis", color_discrete_map=WARNA_JENIS,
                     labels={"nilai_T": "Rp triliun"})
        fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: Rp%{y:,.2f} T<extra></extra>")
        tampil(gaya_grup(rapikan(fig, 340, periode=True), ".2f", 380, 9))
    with c2:
        judul_grafik("Komposisi portofolio: Jawa Timur vs nasional", f"Persen dari total investasi · {label_bulan(bulan)}")
        dn = po[po.bulan == bulan]
        top = dn.groupby("instrumen").nilai_T.sum().nlargest(6).index.tolist()

        def porsi(df, nama):
            df = df.assign(grup=np.where(df.instrumen.isin(top), df.instrumen, "Lainnya"))
            s = df.groupby("grup").nilai_T.sum()
            return (s / s.sum() * 100).rename("pct").reset_index().assign(wilayah=nama)

        m = pd.concat([porsi(dn[dn.provinsi == "JAWA TIMUR"], "Jawa Timur"), porsi(dn, "Nasional")])
        fig = px.bar(m, x="pct", y="grup", color="wilayah", orientation="h", barmode="group",
                     category_orders={"grup": (top + ["Lainnya"])[::-1], "wilayah": ["Jawa Timur", "Nasional"]},
                     color_discrete_map={"Jawa Timur": MERAH, "Nasional": "#9A9A9A"}, labels={"pct": "%"})
        fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor="#EFE9E9")
        fig.update_yaxes(title_text=None)
        tampil(rapikan(fig, 340))

    judul_grafik("Kinerja Jawa Timur dibandingkan nasional", "ROA dan ROI kumulatif tahun berjalan (%)")
    d = jt_na[jt_na.rasio.isin(["ROA", "ROI Realisasi", "ROI Realisasi+Unrealisasi"])].copy()
    d["periode"] = d.bulan.map(label_axis)
    fig = px.line(d, x="periode", y="nilai", color="wilayah", facet_col="rasio", markers=True,
                  color_discrete_map={"Jawa Timur": MERAH, "Nasional": ARANG}, line_dash="wilayah",
                  line_dash_map={"Jawa Timur": "solid", "Nasional": "dash"},
                  category_orders={"rasio": ["ROA", "ROI Realisasi", "ROI Realisasi+Unrealisasi"]},
                  labels={"nilai": "%"})
    fig.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1]}</b>"))
    fig.update_xaxes(categoryorder="array", categoryarray=URUTAN_LABEL, title_text=None)
    tampil(rapikan(fig, 360, facet=True))



def tabel_data(df, **kw):
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def render_data(D, awal, akhir):
    po, kunci, piutang, nas, en, P = D["po"], D["kunci"], D["piutang"], D["nas"], D["en"], D["P"]
    seksi("Data yang digunakan")
    st.caption("Seluruh analisis Dana Pensiun bersumber dari data publik Portal Data OJK "
               "(Dana Pensiun Konvensional), diunduh dalam format CSV.")
    jumlah_bulan = len(sorted(kunci.bulan.unique()))
    c = st.columns(4)
    with c[0]:
        kpi("Periode data", f"{label_bulan(awal)} - {label_bulan(akhir)}", catatan=f"{jumlah_bulan} bulan")
    with c[1]:
        kpi("Dataset dipakai", "4", catatan="portofolio, aset neto, rasio, entitas")
    with c[2]:
        kpi("Jenis dana", "3", catatan="DKPPMP, DKPPIP, DPLK")
    with c[3]:
        kpi("Cakupan wilayah", f"{en[en.provinsi != 'Tidak diketahui'].provinsi.nunique()} provinsi",
            catatan="dimensi DATI1 pada data")

    st.write("")
    judul_grafik("Dataset", "File CSV sumber dan tab dashboard yang memakainya")
    tabel_data(pd.DataFrame([
        ["Portofolio Investasi", "Dana Pensiun Konvensional Portofolio Investasi", "Nilai investasi per instrumen "
         "(saham, obligasi, deposito, reksa dana, dll.)", "Portofolio Investasi, Wilayah & Entitas, Fokus Jawa Timur"],
        ["Laporan Aset Neto", "Dana Pensiun Konvensional Laporan Aset Neto", "Posisi aset, liabilitas, aset neto, "
         "dan piutang iuran", "Ringkasan, Aset Neto, Wilayah & Entitas, Fokus Jawa Timur"],
        ["Laporan Rasio Keuangan", "Dana Pensiun Konvensional Laporan Rasio Keuangan", "Pembilang dan penyebut "
         "ROA, ROI, dan rasio investasi terhadap aset", "Ringkasan, Kinerja, Fokus Jawa Timur"],
        ["Jumlah Entitas Izin Aktif", "Dana Pensiun Konvensional Jumlah Entitas Izin Aktif", "Jumlah dana pensiun "
         "berizin aktif", "Ringkasan, Wilayah & Entitas"],
    ], columns=["Dataset", "File sumber", "Isi", "Dipakai pada tab"]))

    judul_grafik("Dimensi data", "Pengelompokan yang ada pada setiap dataset")
    tabel_data(pd.DataFrame([
        ["Bulan", "Periode laporan", f"{label_bulan(awal)} - {label_bulan(akhir)}"],
        ["Jenis dana (Industry Code)", "Jenis dana pensiun", "DKPPMP, DKPPIP, DPLK"],
        ["Kelompok total aset", "Ukuran dana pensiun menurut total aset", ", ".join(sorted(en.kel_aset.dropna().astype(str).unique()))],
        ["Provinsi (DATI1)", "Lokasi dana pensiun", f"{en.provinsi.nunique()} nilai, termasuk 'Tidak diketahui'"],
    ], columns=["Dimensi", "Arti", "Nilai"]))

    judul_grafik("Variabel", "Variabel yang dianalisis, beserta definisi dan satuannya")
    tabel_data(pd.DataFrame([
        ["Aset neto", "Aset dikurangi liabilitas; dana yang menjadi hak peserta", "Rp triliun", "Laporan Aset Neto"],
        ["Investasi", "Total aset yang ditempatkan pada instrumen investasi", "Rp triliun", "Laporan Aset Neto"],
        ["Aset lancar non-investasi", "Aset lancar di luar investasi (mis. kas)", "Rp triliun", "Laporan Aset Neto"],
        ["Aset operasional / aset lain-lain", "Aset penunjang operasional dan aset lainnya", "Rp triliun", "Laporan Aset Neto"],
        ["Liabilitas", "Kewajiban dana pensiun", "Rp triliun", "Laporan Aset Neto"],
        ["Piutang iuran", "Iuran normal pemberi kerja, iuran normal peserta, iuran sukarela, iuran tambahan "
         "yang belum diterima (DKPPMP dan DKPPIP)", "Rp triliun", "Laporan Aset Neto"],
        ["Nilai instrumen investasi", "Nilai investasi menurut instrumen: saham, obligasi korporasi, surat berharga BI, "
         "sukuk, reksa dana, DIRE, DINFRA, dll.", "Rp triliun", "Portofolio Investasi"],
        ["Porsi instrumen", "Nilai instrumen dibagi total investasi", "%", "Dihitung dari Portofolio Investasi"],
        ["HHI portofolio", "Indeks konsentrasi: jumlah kuadrat porsi instrumen (makin tinggi, makin terkonsentrasi)",
         "indeks", "Dihitung dari Portofolio Investasi"],
        ["ROA", "Hasil usaha dibanding total aset", "%", "Rasio Keuangan"],
        ["ROI realisasi", "Hasil investasi yang sudah terealisasi dibanding investasi", "%", "Rasio Keuangan"],
        ["ROI realisasi + unrealisasi", "Hasil investasi termasuk keuntungan yang belum terealisasi", "%", "Rasio Keuangan"],
        ["Rasio investasi/aset", "Porsi aset yang ditempatkan sebagai investasi", "%", "Rasio Keuangan"],
        ["Jumlah entitas", "Banyaknya dana pensiun berizin aktif", "entitas", "Jumlah Entitas Izin Aktif"],
    ], columns=["Variabel", "Definisi", "Satuan", "Dataset"]))
    st.caption("Rasio agregat (ROA, ROI, rasio investasi/aset) dihitung tertimbang: jumlah pembilang dibagi jumlah "
               "penyebut seluruh entitas, bukan rata-rata sederhana antar entitas.")

    seksi("Tampilan data")
    # file Laporan Aset Neto memuat komponen neraca dan piutang iuran: digabung agar 1 file = 1 tabel
    aset_neto = pd.concat([kunci, piutang.rename(columns={"baris": "komponen"})], ignore_index=True)
    pilihan = {
        "Laporan Aset Neto": (aset_neto, {"bulan": "Bulan", "jenis": "Jenis dana", "kel_aset": "Kelompok total aset",
                                          "provinsi": "Provinsi", "komponen": "Komponen / jenis iuran",
                                          "nilai_T": "Nilai (Rp triliun)"}),
        "Portofolio Investasi": (po, {"bulan": "Bulan", "jenis": "Jenis dana", "kel_aset": "Kelompok total aset",
                                      "instrumen": "Instrumen", "provinsi": "Provinsi", "nilai_T": "Nilai (Rp triliun)"}),
        "Laporan Rasio Keuangan": (nas, {"bulan": "Bulan", "jenis": "Jenis dana", "rasio": "Rasio",
                                            "pemb": "Pembilang", "peny": "Penyebut", "nilai": "Nilai (%)"}),
        "Jumlah Entitas Izin Aktif": (en, {"bulan": "Bulan", "jenis": "Jenis dana", "kel_aset": "Kelompok total aset",
                                           "provinsi": "Provinsi", "n": "Jumlah entitas"}),
    }
    nama = st.selectbox("Pilih data yang ingin ditampilkan", list(pilihan), key="dp_pilih_data")
    df, kolom = pilihan[nama]
    df = df[[k for k in kolom if k in df.columns]].rename(columns=kolom)
    st.caption(f"{len(df):,} baris x {df.shape[1]} kolom".replace(",", "."))
    tabel_data(df, height=380)
    st.download_button("Unduh tabel ini (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{nama}.csv", mime="text/csv", key="dp_unduh")


def render_konteks():
    """Penjelasan singkat untuk pengguna awam: apa itu dana pensiun dan LKM."""
    with st.expander("Apa itu Dana Pensiun dan LKM? (klik untuk membuka / menutup)", expanded=True):
        c1, c2 = st.columns(2)
        c1.markdown(
            '<div class="konteks"><h4>Dana Pensiun</h4>'
            '<p>Dana pensiun adalah badan hukum yang mengelola dan menjalankan program yang menjanjikan manfaat '
            'pensiun bagi pesertanya. Dananya berasal dari iuran peserta dan/atau pemberi kerja, lalu '
            'diinvestasikan (misalnya di obligasi, saham, deposito, dan reksa dana) agar cukup untuk membayar '
            'manfaat saat peserta pensiun. Dana pensiun diawasi OJK.</p>'
            '<p><b>Jenis yang dianalisis:</b></p><ul>'
            '<li><b>DKPPMP</b>: dana pensiun pemberi kerja dengan program manfaat pasti. Besar manfaat pensiun '
            'sudah ditetapkan di awal lewat rumus.</li>'
            '<li><b>DKPPIP</b>: dana pensiun pemberi kerja dengan program iuran pasti. Besar iuran ditetapkan, '
            'manfaat bergantung pada hasil investasi.</li>'
            '<li><b>DPLK</b>: dana pensiun lembaga keuangan, dikelola bank atau perusahaan asuransi jiwa dan '
            'terbuka untuk perorangan maupun karyawan perusahaan.</li></ul>'
            '<p><b>Istilah penting:</b> <i>aset neto</i> = aset dikurangi liabilitas (dana yang menjadi hak '
            'peserta); <i>ROI</i> = hasil investasi dibanding dana yang diinvestasikan.</p></div>',
            unsafe_allow_html=True)
        c2.markdown(
            '<div class="konteks"><h4>Lembaga Keuangan Mikro (LKM)</h4>'
            '<p>LKM adalah lembaga keuangan khusus yang didirikan untuk memberi jasa pengembangan usaha dan '
            'pemberdayaan masyarakat, terutama pelaku usaha mikro dan masyarakat berpenghasilan rendah. LKM '
            'berbentuk koperasi atau perseroan terbatas (UU No. 1 Tahun 2013) dan diawasi OJK.</p>'
            '<p><b>Kegiatan utamanya:</b></p><ul>'
            '<li>menyalurkan pinjaman atau pembiayaan usaha skala mikro,</li>'
            '<li>mengelola simpanan masyarakat,</li>'
            '<li>memberi jasa konsultasi pengembangan usaha.</li></ul>'
            '<p><b>Istilah penting:</b> <i>ekuitas</i> = modal milik LKM; <i>SHU</i> = sisa hasil usaha (laba '
            'tahun berjalan); <i>BOPO</i> = beban operasional dibanding pendapatan operasional (makin kecil '
            'makin efisien); <i>pinjaman/simpanan</i> = seberapa besar simpanan yang disalurkan sebagai '
            'pinjaman.</p></div>',
            unsafe_allow_html=True)
        st.caption("Dashboard ini menyajikan analisis deskriptif data publik dari Portal Data OJK: "
                   "gunakan tab di bawah untuk membuka masing-masing topik.")


def render_lkm():
    """Bagian LKM. Seluruh logika ada di lkm_section.py (data: file CSV LKM di folder data/).
    Fungsi tampilan dan palet dari file ini diteruskan agar gaya grafiknya seragam dengan bagian Dana Pensiun."""
    ui = SimpleNamespace(
        kpi=kpi, judul_grafik=judul_grafik, seksi=seksi, tampil=tampil, rapikan=rapikan,
        angka=angka, sg=sg, arah_delta=arah_delta, gaya_grup=gaya_grup, peta_warna=peta_warna, muat_geo=muat_geo,
        MERAH=MERAH, MERAH_TUA=MERAH_TUA, MERAH_TERANG=MERAH_TERANG, MERAH_MUDA=MERAH_MUDA,
        ARANG=ARANG, ABU=ABU, ABU_MUDA=ABU_MUDA, EMAS=EMAS, HIJAU=HIJAU,
        WARNA_INSTR=WARNA_INSTR, SKALA_URUT=SKALA_URUT, SKALA_DIV=SKALA_DIV, ABU_PETA=ABU_PETA)
    lkm_section.render(ui, DATA_DIR, FILTER_LKM)


# =====================================================================
# 7. HALAMAN UTAMA
# =====================================================================
pasang_css()
DATA_PENUH = muat_semua()
SEMUA_BULAN = sorted(DATA_PENUH["kunci"].bulan.unique())

hero(f"Periode data: {label_bulan(SEMUA_BULAN[0])} - {label_bulan(SEMUA_BULAN[-1])}")

with st.sidebar:
    ojk_logo = uri_aset("ojk", tinggi=120, crop=True)
    if ojk_logo:
        st.markdown(f'<img src="{ojk_logo}" style="height:38px;margin-bottom:6px"/>', unsafe_allow_html=True)
    st.markdown("### Filter Dana Pensiun")
    jenis_pilih = st.selectbox("Jenis dana pensiun", ["Semua"] + JENIS_DANA, format_func=lambda j: NAMA_JENIS[j])
    BULAN_LIST = pilih_bulan(SEMUA_BULAN, "dp")
    st.caption("Filter Dana Pensiun berlaku untuk tab Dana Pensiun: kartu indikator, peta, dan sebagian grafik. "
               "Grafik tren menampilkan semua jenis dana sekaligus. Angka kartu memakai bulan terakhir yang "
               "dicentang; perubahan dihitung sejak bulan pertama yang dicentang.")
    st.markdown("---")
    st.markdown("### Filter LKM")
    FILTER_LKM = lkm_section.filter_sidebar(DATA_DIR, pilih_bulan)
    st.markdown("---")
    st.markdown("**Penyusun**")
    for p in PENYUSUN:
        st.caption(p)
    st.markdown("---")
    st.caption("Sumber: Portal Data OJK. Angka dalam Rp triliun kecuali dinyatakan lain.")

DP_SIAP = len(BULAN_LIST) >= 2
if DP_SIAP:                                  # data Dana Pensiun hanya memuat bulan yang dicentang
    DATA = {k: v[v.bulan.isin(BULAN_LIST)] for k, v in DATA_PENUH.items()}
    AWAL, AKHIR = BULAN_LIST[0], BULAN_LIST[-1]
    bulan_pilih = AKHIR
    TAHUN_TUNGGAL = len({b[:4] for b in BULAN_LIST}) == 1
    URUTAN_LABEL = [label_axis(b) for b in BULAN_LIST]

render_konteks()
tab_dp, tab_lkm = st.tabs(["Dana Pensiun", "LKM"])
with tab_dp:
    if not DP_SIAP:
        st.warning("Centang minimal dua bulan pada Filter Dana Pensiun di sidebar.")
    else:
        st.caption(f"Bulan ditampilkan: {', '.join(label_bulan(b) for b in BULAN_LIST)}. "
                   f"Angka kartu = posisi {label_bulan(AKHIR)}; perubahan dihitung terhadap {label_bulan(AWAL)}.")
        t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Ringkasan", "Portofolio Investasi", "Aset Neto", "Kinerja",
                                              "Wilayah & Entitas", "Fokus Jawa Timur", "Data & Variabel"])
        with t1:
            render_ringkasan(DATA, bulan_pilih, jenis_pilih, AWAL, AKHIR)
        with t2:
            render_portofolio(DATA, bulan_pilih, jenis_pilih, AWAL)
        with t3:
            render_aset_neto(DATA, bulan_pilih, jenis_pilih, AWAL)
        with t4:
            render_kinerja(DATA, bulan_pilih, AWAL)
        with t5:
            render_wilayah(DATA, bulan_pilih, jenis_pilih, AWAL)
        with t6:
            render_jatim(DATA, bulan_pilih, AWAL)
        with t7:
            render_data(DATA, AWAL, AKHIR)
with tab_lkm:
    render_lkm()

st.markdown(f'<div class="foot">{INSTANSI}<br>Data: Portal Data OJK (Dana Pensiun Konvensional). '
            f'Dashboard ini bersifat analisis deskriptif untuk keperluan akademik.</div>', unsafe_allow_html=True)