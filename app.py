"""CardioSound Lab — dashboard Streamlit untuk analisis suara detak jantung (MFCC + DTW).
Jalankan:  streamlit run app.py"""
import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import librosa
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import core
import results_data as R
from theme import (ACCENT, BORDER, CLASS_COLORS, MUTED, SURFACE2, card_title, chip, finding, inject_css,
                   kpi, page_header, style_fig)

CLASSES = core.CLASS_ORDER
st.set_page_config(page_title="CardioSound Lab", page_icon="🫀", layout="wide")
inject_css()

# =============================================================================================
# Data & cache
# =============================================================================================
@st.cache_data(show_spinner="Memindai dataset…")
def load_meta(data_dir):
    return core.scan_dataset(data_dir)


@st.cache_resource(show_spinner="Menyiapkan fitur MFCC untuk subset analisis (sekali saja)…")
def load_reference(data_dir):
    sub = core.make_subset(load_meta(data_dir))
    sigs, raws = [], []
    for p in sub["path"]:
        s = core.preprocess_file(p)
        sigs.append(s)
        raws.append(core.mfcc_raw(s))
    return dict(sub=sub, sigs=sigs, raws=raws, feats=[core.cmn(r) for r in raws],
                X=np.array([core.summary_vector(s, r) for s, r in zip(sigs, raws)]),
                y=sub["label"].to_numpy().astype(str))


@st.cache_data(show_spinner=False)
def processed(path):
    sig = core.preprocess_file(path)
    return sig, core.mfcc_raw(sig)


@st.cache_resource(show_spinner=False)
def fit_svm(_ref, data_dir, exclude):
    keep = np.array([i for i in range(len(_ref["y"])) if i != exclude])
    model = make_pipeline(StandardScaler(),
                          SVC(C=3, gamma="scale", class_weight="balanced", probability=True,
                              random_state=core.SEED))
    model.fit(_ref["X"][keep], _ref["y"][keep])
    return model


def distance_matrix(ref):
    key = hashlib.md5("".join(ref["sub"]["file"]).encode()).hexdigest()[:10]
    f = Path(__file__).parent / ".cache" / f"D_{key}.npy"
    if f.exists():
        return np.load(f)
    bar = st.progress(0.0, text="Menghitung jarak DTW semua pasangan (±30 dtk, sekali saja)…")
    D = core.pairwise_dtw(ref["feats"], progress=lambda v: bar.progress(v))
    bar.empty()
    f.parent.mkdir(exist_ok=True)
    np.save(f, D)
    return D


def label_of(ref, i):
    return f"{ref['sub'].loc[i, 'label']} · {ref['sub'].loc[i, 'file']}"


# =============================================================================================
# Sidebar
# =============================================================================================
PAGES = ["▦  Ringkasan", "♪  Jelajah Suara", "⇄  Lab DTW", "◎  Klasifikasi", "▤  Hasil Notebook",
         "✦  Executive Summary"]
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">♥</div><div><div class="name">CardioSound Lab</div>'
                '<div class="tag">MFCC · DTW · Heartbeat</div></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigasi", PAGES, label_visibility="collapsed")
    with st.expander("Sumber data"):
        user_dir = st.text_input("Folder dataset (opsional)", value="",
                                 help="Folder berisi set_a/ dan set_b/. Kosongkan untuk memakai ./data, "
                                      "env HEARTBEAT_DIR, atau unduh otomatis via kagglehub.")
    st.markdown('<div class="side-note">Eksplorasi akademik, <b>bukan alat diagnosis</b>. '
                'Dataset: Heartbeat Sounds (Kaggle, kinguistics).</div>', unsafe_allow_html=True)

STATIC_PAGES = {PAGES[4], PAGES[5]}
df = ref = data_dir = None
if page not in STATIC_PAGES:
    data_dir = core.find_data_dir(user_dir.strip() or None)
    if data_dir is None:
        page_header("Dataset belum ditemukan", "Halaman ini memerlukan file audio.", live=False)
        st.error("Folder dataset tidak ditemukan dan unduhan otomatis gagal.")
        st.markdown("""
**Pilih salah satu:**
1. Unduh [Heartbeat Sounds](https://www.kaggle.com/datasets/kinguistics/heartbeat-sounds), ekstrak ke folder
   `data/` di sebelah `app.py` (harus ada `data/set_a/` dan `data/set_b/`).
2. Atau isi **Sumber data → Folder dataset** di sidebar.
3. Atau set environment variable `HEARTBEAT_DIR`, atau login kagglehub agar unduhan otomatis berhasil.

Halaman **Hasil Notebook** dan **Executive Summary** tetap bisa dibuka tanpa dataset.""")
        st.stop()
    df = load_meta(data_dir)
    ref = load_reference(data_dir)

# =============================================================================================
# 1. Ringkasan
# =============================================================================================
def page_overview():
    page_header("Ringkasan Dataset & Temuan Utama",
                "Apakah bunyi jantung normal, murmur, extrahls, extrastole, dan artifact dapat dibedakan "
                "lewat MFCC dan Dynamic Time Warping?")
    lab = df[df["label"].isin(CLASSES)]
    c = st.columns(4)
    c[0].markdown(kpi("Total rekaman", f"{len(df)}", f"{(~df['ok']).sum()} file rusak"), unsafe_allow_html=True)
    c[1].markdown(kpi("Berlabel", f"{len(lab)}", f"{len(df) - len(lab)} tanpa label (test)"), unsafe_allow_html=True)
    c[2].markdown(kpi("Subset analisis", f"{len(ref['y'])}", "maks. 40 klip per kelas"), unsafe_allow_html=True)
    c[3].markdown(kpi("Balanced acc. terbaik", f"{R.HEADLINE['best_bal']:.2f}",
                      f"{R.HEADLINE['best_name']} · acak = 0.20", hot=True), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([1, 1.4])
    with a.container(border=True):
        card_title("Komposisi kelas", "Seluruh rekaman")
        cnt = df["label"].value_counts().reset_index()
        cnt.columns = ["label", "jumlah"]
        fig = px.pie(cnt, names="label", values="jumlah", hole=.62, color="label", color_discrete_map=CLASS_COLORS)
        fig.update_traces(textinfo="value", marker=dict(line=dict(color="#121820", width=3)))
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with b.container(border=True):
        card_title("Kelas × set perekaman", "Kelas dan perangkat saling terkait (confounding)")
        ct = pd.crosstab(df["label"], df["set_name"]).reindex(CLASSES + ["unlabelled"]).fillna(0).reset_index()
        fig = px.bar(ct.melt(id_vars="label", var_name="set", value_name="jumlah"), x="label", y="jumlah",
                     color="set", barmode="group", color_discrete_sequence=[ACCENT, "#4DD8E6", "#8B93FF"])
        fig.update_xaxes(title=""); fig.update_yaxes(title="")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    a, b = st.columns([1.4, 1])
    with a.container(border=True):
        card_title("Distribusi durasi (detik)", "Artifact selalu tepat 9 detik: panjang klip bisa jadi petunjuk kelas")
        d = df[df["ok"] & df["label"].isin(CLASSES)]
        fig = px.box(d, x="label", y="duration", color="label", color_discrete_map=CLASS_COLORS,
                     category_orders={"label": CLASSES})
        fig.update_xaxes(title=""); fig.update_yaxes(title="")
        st.plotly_chart(style_fig(fig, 320, legend=False), use_container_width=True)
    with b.container(border=True):
        card_title("Alur analisis")
        for n, t, desc in [(1, "Preprocessing", "resample 4 kHz · band-pass 25–400 Hz · jendela 5 dtk berenergi terbesar"),
                           (2, "Fitur MFCC", "13 koefisien · jendela 64 ms · hop 16 ms · CMN per klip"),
                           (3, "Jarak DTW", "implementasi sendiri (divalidasi vs librosa)"),
                           (4, "Klasifikasi", "k-NN, template matching, SVM / Random Forest"),
                           (5, "Evaluasi", "LOO, 5-fold, bootstrap, uji lintas set")]:
            st.markdown(f'<div class="step"><div class="n">{n}</div><div><div class="t">{t}</div>'
                        f'<div class="d">{desc}</div></div></div>', unsafe_allow_html=True)

    st.markdown("##### Temuan kunci")
    f = st.columns(3)
    f[0].markdown(finding("DTW mengalahkan pembanding tanpa pelurusan waktu",
                          "Macro-F1 0.59 vs 0.21 (lock-step) dan 0.19 (Euclid-interpolasi); selang kepercayaan 95% "
                          "selisihnya tidak mencakup 0."), unsafe_allow_html=True)
    f[1].markdown(finding("…tetapi tidak lebih baik dari statistik MFCC",
                          "Selisih +0.011 (CI −0.08 s.d. 0.10). Fitur ringkas + SVM bahkan lebih tinggi: "
                          "macro-F1 0.69 vs 0.58.", "warn"), unsafe_allow_html=True)
    f[2].markdown(finding("Waspadai jalan pintas perangkat",
                          "Asal set bisa ditebak dengan balanced acc. 0.84, dan skor turun dari 0.72 ke 0.52 "
                          "saat uji lintas set.", "bad"), unsafe_allow_html=True)


# =============================================================================================
# 2. Jelajah suara
# =============================================================================================
def page_explorer():
    page_header("Jelajah Suara", "Putar rekaman, bandingkan sebelum/sesudah preprocessing, dan lihat "
                                 "waveform, spektrogram, serta MFCC.")
    c1, c2, c3 = st.columns([1, 1, 2.2])
    cls = c1.selectbox("Kelas", CLASSES + ["unlabelled"])
    sname = c2.selectbox("Set", ["semua", "set_a", "set_b"])
    d = df[(df["ok"]) & (df["label"] == cls)]
    if sname != "semua":
        d = d[d["set_name"] == sname]
    if d.empty:
        st.warning("Tidak ada rekaman untuk kombinasi ini (mis. extrastole hanya ada di Set B).")
        return
    file = c3.selectbox("Rekaman", d["file"].tolist())
    row = d[d["file"] == file].iloc[0]
    sig, raw = processed(row["path"])
    y_raw = core.load_raw(row["path"], dur=core.MAX_SEC)

    m = st.columns(4)
    m[0].markdown(kpi("Kelas", chip(cls) if cls != "unlabelled" else "—", CLASS_INFO_OF(cls)), unsafe_allow_html=True)
    m[1].markdown(kpi("Durasi asli", f"{row['duration']:.1f} s", f"dianalisis {len(sig) / core.SR:.1f} s"), unsafe_allow_html=True)
    m[2].markdown(kpi("Sampling rate asli", f"{int(row['sr0']):,} Hz".replace(",", "."), f"→ {core.SR} Hz"), unsafe_allow_html=True)
    m[3].markdown(kpi("Set / noisy", row["set_name"].replace("_", " ").upper(), "rekaman bising" if row["noisy"] else "tidak ditandai bising"), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns(2)
    with a.container(border=True):
        card_title("Audio asli")
        st.audio(row["path"])
    with b.container(border=True):
        card_title("Setelah preprocessing", "band-pass 25–400 Hz + normalisasi puncak")
        st.audio(core.to_wav_bytes(sig), format="audio/wav")

    color = CLASS_COLORS.get(cls, ACCENT)
    t1, t2, t3, t4 = st.tabs(["Waveform", "Spektrogram", "MFCC", "Spektrum daya"])
    with t1:
        t = np.arange(len(sig)) / core.SR
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08,
                            subplot_titles=("Sebelum (di-resample)", "Sesudah preprocessing"))
        fig.add_trace(go.Scattergl(x=np.arange(len(y_raw)) / core.SR, y=y_raw, line=dict(color="#6B7686", width=1)), 1, 1)
        fig.add_trace(go.Scattergl(x=t, y=sig, line=dict(color=color, width=1)), 2, 1)
        fig.update_xaxes(title_text="detik", row=2, col=1)
        st.plotly_chart(style_fig(fig, 420, legend=False), use_container_width=True)
    with t2:
        S = core.spectrogram_db(sig)
        freqs = librosa.fft_frequencies(sr=core.SR, n_fft=core.N_FFT)
        msk = freqs <= 800
        times = librosa.frames_to_time(np.arange(S.shape[1]), sr=core.SR, hop_length=core.HOP)
        fig = go.Figure(go.Heatmap(z=S[msk], x=times, y=freqs[msk], colorscale="Magma", zmin=-70, zmax=0,
                                   colorbar=dict(title="dB")))
        fig.update_xaxes(title="detik"); fig.update_yaxes(title="Hz")
        st.plotly_chart(style_fig(fig, 380, legend=False), use_container_width=True)
    with t3:
        M = core.cmn(raw).T
        fig = go.Figure(go.Heatmap(z=M, x=np.arange(M.shape[1]) * core.HOP / core.SR, y=[f"c{i}" for i in range(M.shape[0])],
                                   colorscale="RdBu_r", zmid=0, colorbar=dict(title="CMN")))
        fig.update_xaxes(title="detik")
        st.plotly_chart(style_fig(fig, 380, legend=False), use_container_width=True)
        st.caption("Denyut berulang tampak sebagai pita vertikal periodik, terutama pada c0 (kontur energi).")
    with t4:
        from scipy.signal import welch
        fig = go.Figure()
        for y_, nm, col in [(y_raw, "sebelum", "#6B7686"), (sig, "sesudah", color)]:
            f_, P = welch(y_, fs=core.SR, nperseg=512)
            fig.add_trace(go.Scatter(x=f_, y=P, name=nm, line=dict(color=col)))
        fig.add_vrect(x0=core.BAND_HZ[0], x1=core.BAND_HZ[1], fillcolor="gold", opacity=.12, line_width=0)
        fig.update_yaxes(type="log", title="daya"); fig.update_xaxes(title="Hz", range=[0, 1000])
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)


def CLASS_INFO_OF(cls):
    return core.CLASS_INFO.get(cls, "Tidak berlabel (data uji Kaggle).")[:60]


# =============================================================================================
# 3. Lab DTW
# =============================================================================================
def page_dtw():
    page_header("Laboratorium DTW", "Pilih dua klip dan lihat bagaimana DTW meluruskan waktu di antara keduanya.")
    n = len(ref["y"])
    opts = list(range(n))
    c1, c2, c3 = st.columns([1.6, 1.6, 1])
    ia = c1.selectbox("Klip A", opts, index=0, format_func=lambda i: label_of(ref, i))
    ib = c2.selectbox("Klip B", opts, index=min(n - 1, 45), format_func=lambda i: label_of(ref, i))
    rad = c3.select_slider("Pita Sakoe–Chiba (frame)", ["penuh", 40, 20, 10, 5], value="penuh",
                           help="1 frame = 16 ms. 'penuh' = tanpa batas.")
    radius = -1 if rad == "penuh" else int(rad)
    A, B = ref["feats"][ia], ref["feats"][ib]
    path, Dm, _ = core.dtw_path(A, B, radius)
    pp = np.array(path)
    d_dtw = Dm[-1, -1] / (len(A) + len(B))
    d_lock = core.lockstep(A, B)
    warp_ms = np.abs(pp[:, 0] - pp[:, 1]).mean() * core.HOP / core.SR * 1000

    m = st.columns(4)
    m[0].markdown(kpi("Jarak DTW", f"{d_dtw:.3f}", "ternormalisasi (N+M)", hot=True), unsafe_allow_html=True)
    m[1].markdown(kpi("Jarak lock-step", f"{d_lock:.3f}", "tanpa pelurusan waktu"), unsafe_allow_html=True)
    m[2].markdown(kpi("Simpangan rata-rata", f"{warp_ms:.0f} ms", "jalur vs diagonal"), unsafe_allow_html=True)
    same = ref["y"][ia] == ref["y"][ib]
    m[3].markdown(kpi("Pasangan", "Sekelas" if same else "Beda kelas", f"{ref['y'][ia]} vs {ref['y'][ib]}"), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([1.15, 1])
    with a.container(border=True):
        card_title("Biaya akumulasi & jalur DTW", "Gelap = murah. Putus-putus = diagonal (tanpa warping)")
        Z = Dm[1:, 1:].T.copy()
        Z[np.isinf(Z)] = np.nan
        fig = go.Figure(go.Heatmap(z=Z, colorscale="Viridis", showscale=False))
        fig.add_trace(go.Scatter(x=pp[:, 0], y=pp[:, 1], mode="lines", line=dict(color="white", width=2), name="jalur DTW"))
        fig.add_trace(go.Scatter(x=[0, len(A) - 1], y=[0, len(B) - 1], mode="lines",
                                 line=dict(color="#FF6B8A", dash="dash"), name="diagonal"))
        fig.update_xaxes(title="frame klip A"); fig.update_yaxes(title="frame klip B")
        st.plotly_chart(style_fig(fig, 430), use_container_width=True)
    with b.container(border=True):
        card_title("Dengarkan kedua klip", "Setelah preprocessing")
        for idx, nm in [(ia, "A"), (ib, "B")]:
            st.markdown(f"**{nm}** {chip(ref['y'][idx])} `{ref['sub'].loc[idx, 'file']}`", unsafe_allow_html=True)
            st.audio(core.to_wav_bytes(ref["sigs"][idx]), format="audio/wav")
        card_title("Kontur energi (c0) setelah dilurus", "Setiap titik jalur memasangkan frame A dengan frame B")
        ca, cb = A[pp[:, 0], 0], B[pp[:, 1], 0]
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=ca, name="A", line=dict(color=CLASS_COLORS[ref["y"][ia]])))
        fig.add_trace(go.Scatter(y=cb, name="B", line=dict(color=CLASS_COLORS[ref["y"][ib]])))
        fig.update_xaxes(title="langkah jalur")
        st.plotly_chart(style_fig(fig, 220), use_container_width=True)

    with st.expander("Matriks jarak DTW seluruh subset (butuh ±30 detik pertama kali)"):
        if st.button("Hitung / muat matriks", type="primary"):
            D = distance_matrix(ref)
            y = ref["y"]
            order = np.concatenate([np.where(y == c)[0] for c in CLASSES])
            x1, x2 = st.columns([1.15, 1])
            with x1:
                fig = go.Figure(go.Heatmap(z=D[np.ix_(order, order)], colorscale="Viridis", colorbar=dict(title="jarak")))
                fig.update_yaxes(autorange="reversed", showticklabels=False); fig.update_xaxes(showticklabels=False)
                st.plotly_chart(style_fig(fig, 420, legend=False), use_container_width=True)
            with x2:
                cm = pd.DataFrame(index=CLASSES, columns=CLASSES, dtype=float)
                for p_ in CLASSES:
                    for q_ in CLASSES:
                        blk = D[np.ix_(y == p_, y == q_)]
                        cm.loc[p_, q_] = blk[blk > 0].mean() if p_ == q_ else blk.mean()
                fig = go.Figure(go.Heatmap(z=cm.values, x=CLASSES, y=CLASSES, colorscale="Teal_r",
                                           text=np.round(cm.values, 2), texttemplate="%{text}"))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(style_fig(fig, 420, legend=False), use_container_width=True)
            within = np.mean([cm.loc[c, c] for c in CLASSES])
            between = np.mean([cm.loc[p_, q_] for p_ in CLASSES for q_ in CLASSES if p_ != q_])
            st.info(f"Rata-rata jarak dalam kelas **{within:.3f}**, antar kelas **{between:.3f}**, "
                    f"rasio **{between / within:.3f}** (mendekati 1 = pemisahan rata-rata lemah; "
                    "klasifikasi 1-NN tetap bisa berfungsi karena hanya butuh tetangga terdekat).")


# =============================================================================================
# 4. Klasifikasi
# =============================================================================================
def page_classify():
    page_header("Klasifikasi & Tetangga Terdekat",
                "Prediksi kelas dengan DTW k-NN dan SVM, lengkap dengan klip referensi terdekatnya.")
    n = len(ref["y"])
    mode = st.radio("Sumber klip", ["Dari dataset (subset analisis)", "Unggah file WAV"], horizontal=True)
    excl, truth = -1, None
    if mode.startswith("Dari"):
        c1, c2 = st.columns([3, 1])
        i = c1.selectbox("Klip uji", list(range(n)), format_func=lambda i: label_of(ref, i))
        k = c2.select_slider("k", [1, 3, 5, 7, 9], value=3)
        excl, truth = i, ref["y"][i]
        sig, raw = ref["sigs"][i], ref["raws"][i]
        feats_q, xq = ref["feats"][i], ref["X"][i]
        st.caption("Klip ini dikeluarkan dari referensi dan dari data latih SVM (leave-one-out), jadi tidak 'menyontek'.")
    else:
        c1, c2 = st.columns([3, 1])
        up = c1.file_uploader("File .wav detak jantung", type=["wav"])
        k = c2.select_slider("k", [1, 3, 5, 7, 9], value=3)
        if up is None:
            st.info("Unggah file .wav untuk dianalisis. Hasilnya hanya eksplorasi, bukan diagnosis.")
            return
        try:
            sig = core.preprocess_file(io.BytesIO(up.getvalue()))
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
            return
        raw = core.mfcc_raw(sig)
        feats_q, xq = core.cmn(raw), core.summary_vector(sig, raw)

    keep = [j for j in range(n) if j != excl]
    with st.spinner("Menghitung jarak DTW ke klip referensi…"):
        dist = core.dtw_to_many(feats_q, [ref["feats"][j] for j in keep])
    order = np.argsort(dist)
    nb = [keep[j] for j in order[:k]]
    votes = Counter(ref["y"][j] for j in nb)
    top = max(votes.values())
    cands = [c for c, v in votes.items() if v == top]
    pred_dtw = ref["y"][nb[0]] if ref["y"][nb[0]] in cands else cands[0]
    svm = fit_svm(ref, data_dir, excl)
    proba = svm.predict_proba(xq.reshape(1, -1))[0]
    pred_svm = svm.classes_[int(np.argmax(proba))]

    a, b, c = st.columns([1.2, 1, 1])
    with a.container(border=True):
        card_title("Klip uji", "Setelah preprocessing")
        if truth:
            st.markdown(f"Label sebenarnya: {chip(truth)}", unsafe_allow_html=True)
        st.audio(core.to_wav_bytes(sig), format="audio/wav")
        t = np.arange(len(sig)) / core.SR
        fig = go.Figure(go.Scattergl(x=t, y=sig, line=dict(color=ACCENT, width=1)))
        st.plotly_chart(style_fig(fig, 170, legend=False), use_container_width=True)
    for col, title, pred, sub in [(b, f"DTW {k}-NN", pred_dtw, f"suara {top} dari {k} tetangga"),
                                  (c, "SVM (RBF)", pred_svm, f"probabilitas {proba.max():.0%}")]:
        with col:
            ok = "" if truth is None else ("  ✓" if pred == truth else "  ✗")
            st.markdown(f'<div class="pred-box"><div class="card-sub">{title}</div>'
                        f'<div class="big" style="color:{CLASS_COLORS[pred]}">{pred}{ok}</div>'
                        f'<div class="card-sub">{sub}</div></div>', unsafe_allow_html=True)
            st.caption(core.CLASS_INFO[pred])

    a, b = st.columns([1.5, 1])
    with a.container(border=True):
        card_title(f"{k} klip referensi terdekat (jarak DTW)", "Putar untuk membandingkan secara auditif")
        for rank, j in enumerate(nb, 1):
            r1, r2, r3 = st.columns([.5, 2.2, 3])
            r1.markdown(f"**#{rank}**")
            r2.markdown(f"{chip(ref['y'][j])}  \n`{ref['sub'].loc[j, 'file'][:28]}`  \njarak **{dist[order[rank - 1]]:.3f}**",
                        unsafe_allow_html=True)
            r3.audio(core.to_wav_bytes(ref["sigs"][j]), format="audio/wav")
    with b.container(border=True):
        card_title("Probabilitas SVM per kelas")
        pr = pd.DataFrame({"kelas": svm.classes_, "p": proba}).set_index("kelas").reindex(CLASSES).reset_index()
        fig = px.bar(pr, x="p", y="kelas", orientation="h", color="kelas", color_discrete_map=CLASS_COLORS)
        fig.update_xaxes(range=[0, 1], title=""); fig.update_yaxes(title="", autorange="reversed")
        st.plotly_chart(style_fig(fig, 280, legend=False), use_container_width=True)
        st.caption("Catatan: 'normal' paling sering salah dikenali (recall SVM 0.20, DTW 0.48). "
                   "Kelas extrahls/artifact hanya ada di Set A sehingga bisa terbantu tanda tangan perangkat.")


# =============================================================================================
# 5. Hasil notebook (statis)
# =============================================================================================
def page_results():
    page_header("Hasil Notebook", "Angka dari run notebook (SEED 42, subset 179 klip). Data statis.", live=False)
    t1, t2, t3, t4, t5 = st.tabs(["Perbandingan metode", "Per kelas", "Sensitivitas", "Normalisasi", "Antar-set & clustering"])

    with t1:
        with st.container(border=True):
            card_title("Balanced accuracy & macro-F1", "Garis putus-putus = tebakan acak (0.20)")
            d = R.METHODS.iloc[::-1]
            fig = go.Figure()
            fig.add_bar(y=d["metode"], x=d["balanced_acc"], orientation="h", name="balanced acc.", marker_color=ACCENT)
            fig.add_bar(y=d["metode"], x=d["macro_f1"], orientation="h", name="macro-F1", marker_color="#4DD8E6")
            fig.add_vline(x=.2, line_dash="dot", line_color=MUTED)
            fig.update_xaxes(range=[0, 1]); fig.update_layout(barmode="group")
            st.plotly_chart(style_fig(fig, 560), use_container_width=True)
        a, b = st.columns(2)
        with a.container(border=True):
            card_title("DTW vs pembanding (bootstrap 95%)", "Selisih macro-F1; bermakna bila CI tidak mencakup 0")
            st.dataframe(R.BOOTSTRAP, hide_index=True, use_container_width=True)
        with b.container(border=True):
            card_title("Protokol W12", "1 template acak per kelas × 30 undian")
            st.dataframe(R.W12, hide_index=True, use_container_width=True)
        with st.expander("Tabel lengkap"):
            st.dataframe(R.METHODS, hide_index=True, use_container_width=True)

    with t2:
        a, b = st.columns([1, 1.1])
        with a.container(border=True):
            card_title("Confusion matrix — DTW 1-NN (LOO)", "Baris = asli, kolom = prediksi; sel = jumlah (recall)")
            cm = R.CONF_DTW
            norm = cm.values / cm.values.sum(1, keepdims=True)
            txt = np.array([[f"{cm.values[i, j]}<br>({norm[i, j]:.0%})" for j in range(5)] for i in range(5)])
            fig = go.Figure(go.Heatmap(z=norm, x=CLASSES, y=CLASSES, text=txt, texttemplate="%{text}", showscale=False,
                                       colorscale=[[0, "#18212B"], [1, "#4E7F2E"]], zmin=0, zmax=1))
            fig.update_yaxes(autorange="reversed", title="sebenarnya"); fig.update_xaxes(title="prediksi")
            st.plotly_chart(style_fig(fig, 400, legend=False), use_container_width=True)
        with b.container(border=True):
            card_title("Recall per kelas: DTW vs SVM", "SVM = fitur gabungan, 5-fold")
            rc = pd.DataFrame({"DTW 1-NN": R.REPORT_DTW["recall"], "SVM (RBF)": R.REPORT_SVM["recall"]}).reset_index(names="kelas")
            fig = px.bar(rc.melt(id_vars="kelas"), x="kelas", y="value", color="variable", barmode="group",
                         color_discrete_sequence=[ACCENT, "#4DD8E6"])
            fig.update_yaxes(range=[0, 1.05], title="recall"); fig.update_xaxes(title="")
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)
        x, y_ = st.columns(2)
        x.dataframe(R.REPORT_DTW.round(3), use_container_width=True)
        y_.dataframe(R.REPORT_SVM.round(3), use_container_width=True)
        st.markdown(finding("Hubness pada 1-NN",
                            "Kelas <b>extrastole</b> menyerap 30% prediksi padahal porsinya 22%. Kesalahan terbanyak: "
                            "normal→extrastole (13 klip) dan extrastole→normal (12 klip). Pada SVM, recall normal hanya 0.20, "
                            "dan recall extrahls = 1.00 berasal dari hanya 19 klip yang seluruhnya dari Set A.", "warn"),
                    unsafe_allow_html=True)

    with t3:
        a, b = st.columns(2)
        with a.container(border=True):
            card_title("Pita Sakoe–Chiba: kualitas vs waktu", "Subset 20 klip/kelas")
            d = R.BAND
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=d["radius_frame"], y=d["macro_f1"], name="macro-F1", mode="lines+markers",
                                     line=dict(color=ACCENT, width=3)), secondary_y=False)
            fig.add_trace(go.Scatter(x=d["radius_frame"], y=d["waktu_detik"], name="waktu (dtk)", mode="lines+markers",
                                     line=dict(color="#FF6B8A", dash="dash")), secondary_y=True)
            fig.update_yaxes(range=[0, 1], title_text="macro-F1", secondary_y=False)
            fig.update_yaxes(title_text="detik", secondary_y=True)
            fig.update_xaxes(title="radius (frame)")
            st.plotly_chart(style_fig(fig, 340), use_container_width=True)
            st.caption("Radius 40 frame (640 ms) sama baiknya dengan DTW penuh dan lebih cepat; radius 5 (80 ms) menurunkan skor.")
        with b.container(border=True):
            card_title("Varian fitur MFCC")
            d = R.FEATURES.iloc[::-1]
            fig = go.Figure()
            fig.add_bar(y=d["fitur"], x=d["balanced_acc"], orientation="h", name="balanced acc.", marker_color=ACCENT)
            fig.add_bar(y=d["fitur"], x=d["macro_f1"], orientation="h", name="macro-F1", marker_color="#4DD8E6")
            fig.update_xaxes(range=[0, 1]); fig.update_layout(barmode="group")
            st.plotly_chart(style_fig(fig, 340), use_container_width=True)
            st.caption("Membuang c0 menurunkan macro-F1 sebesar 0.093: kontur energi (pola denyut) memang penting.")

    with t4:
        with st.container(border=True):
            card_title("Cara normalisasi MFCC pada DTW 1-NN", "Garis putus-putus = tebak mayoritas (0.073)")
            d = R.NORM.iloc[::-1]
            fig = go.Figure()
            fig.add_bar(y=d["normalisasi"], x=d["macroF1_LOO"], orientation="h", name="macro-F1 LOO", marker_color=ACCENT)
            fig.add_bar(y=d["normalisasi"], x=d["macroF1_5fold"], orientation="h", name="macro-F1 5-fold", marker_color="#4DD8E6")
            fig.add_vline(x=.073, line_dash="dot", line_color=MUTED)
            fig.update_xaxes(range=[0, 1]); fig.update_layout(barmode="group")
            st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        f = st.columns(2)
        f[0].markdown(finding("CMVN merusak pembeda kelas",
                              "Menyamakan simpangan baku tiap koefisien menurunkan macro-F1 (5-fold) dari 0.58 ke 0.29."), unsafe_allow_html=True)
        f[1].markdown(finding("Tanpa normalisasi tampak terbaik, tapi curiga",
                              "Skor 0.645 mempertahankan level absolut antar klip sehingga rawan mengenali perangkat/set, bukan kondisi jantung.", "warn"),
                      unsafe_allow_html=True)

    with t5:
        a, b = st.columns(2)
        with a.container(border=True):
            card_title("Dalam-set vs lintas-set", "Normal vs murmur, balanced accuracy")
            fig = px.bar(R.CROSS, x="skenario", y="balanced_acc", color="skenario", text="balanced_acc",
                         color_discrete_sequence=[ACCENT, ACCENT, "#FF6B8A", "#FF6B8A"])
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig.update_yaxes(range=[0, 1], title=""); fig.update_xaxes(title="")
            st.plotly_chart(style_fig(fig, 340, legend=False), use_container_width=True)
            st.caption("Rata-rata turun 0.20 (0.72 → 0.52). n uji 65–80, selisih < ±0.12 tak dapat dibedakan dari acak.")
        with b.container(border=True):
            card_title("Seberapa mudah asal set ditebak?")
            c = st.columns(2)
            c[0].markdown(kpi("Balanced acc. tebak set", f"{R.SET_GUESS['bal']:.2f}", f"mayoritas {R.SET_GUESS['majority']:.2f}", hot=True), unsafe_allow_html=True)
            c[1].markdown(kpi("Clustering (ARI)", f"{R.CLUSTER['ari']:.3f}", f"NMI {R.CLUSTER['nmi']:.3f} · purity {R.CLUSTER['purity']:.2f}"), unsafe_allow_html=True)
            st.write("")
            st.dataframe(R.WITHIN_SET, hide_index=True, use_container_width=True)


# =============================================================================================
# 6. Executive summary
# =============================================================================================
def page_summary():
    h = R.HEADLINE
    page_header("Executive Summary", "Ringkasan temuan, jawaban atas pertanyaan analisis, dan keterbatasan.", live=False)
    c = st.columns(4)
    c[0].markdown(kpi("Rekaman", f"{h['n_total']}", f"{h['n_labeled']} berlabel"), unsafe_allow_html=True)
    c[1].markdown(kpi("DTW 1-NN", f"{h['dtw_bal']:.2f}", "balanced acc. (LOO)"), unsafe_allow_html=True)
    c[2].markdown(kpi("SVM + fitur gabungan", f"{h['best_bal']:.2f}", "balanced acc. (5-fold)", hot=True), unsafe_allow_html=True)
    c[3].markdown(kpi("Tebakan acak", f"{h['chance_bal']:.2f}", "5 kelas"), unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        card_title("Tujuan, data, dan metode")
        st.markdown(f"""
Menguji apakah rekaman bunyi jantung (normal, murmur, extrahls, extrastole, artifact) dapat dibedakan memakai
**MFCC + Dynamic Time Warping**, lalu membandingkannya dengan pembanding sederhana. Dari {h['n_total']} rekaman
(Set A + B), {h['n_labeled']} berlabel; subset analisis berisi {h['n_subset']} klip (maks. 40 per kelas). Sinyal di-resample ke
4 kHz, band-pass 25–400 Hz, jendela 5 detik berenergi terbesar, MFCC-13 dengan CMN. DTW diimplementasikan dari nol dan
divalidasi terhadap librosa; evaluasi dengan LOO dan 5-fold, memakai balanced accuracy dan macro-F1.""")

    st.markdown("##### Jawaban atas empat pertanyaan")
    q = st.columns(2)
    q[0].markdown(finding("1. Apakah MFCC cukup membedakan kondisi?",
        "Sebagian. Balanced accuracy terbaik <b>0.72</b> (SVM, fitur gabungan), jauh di atas tebakan acak 0.20. DTW 1-NN mencapai 0.57. "
        "Namun rasio jarak antar/dalam kelas hanya <b>1.05×</b> dan clustering tanpa label gagal (ARI 0.00), jadi pemisahan "
        "kelas oleh jarak rata-rata lemah."), unsafe_allow_html=True)
    q[1].markdown(finding("2. Apakah DTW lebih baik tanpa pelurusan waktu?",
        "Ya, terhadap pembanding tanpa pelurusan waktu: macro-F1 0.59 vs 0.21 (lock-step) dan 0.19 (Euclid-interpolasi), CI 95% selisih "
        "tidak mencakup 0. Terhadap statistik MFCC (mean+std) <b>tidak berbeda nyata</b> (+0.011; CI −0.08 s.d. 0.10), "
        "artinya sebagian besar informasi ada pada warna spektral, bukan ritme."), unsafe_allow_html=True)
    q = st.columns(2)
    q[0].markdown(finding("3. Kelas mudah dan sulit",
        "Untuk DTW, <b>artifact</b> paling mudah (recall 0.72) dan <b>extrahls</b> paling sulit (0.37). Kesalahan terbanyak normal ↔ extrastole "
        "(13 dan 12 klip); extrastole menyerap 30% prediksi (hubness). Pada SVM, recall extrastole naik ke 0.85 tetapi normal hanya 0.20. "
        "Fitur ritme tidak masuk 12 fitur terpenting.", "warn"), unsafe_allow_html=True)
    q[1].markdown(finding("4. Ketahanan antar set",
        "Rendah. Balanced accuracy normal vs murmur turun dari <b>0.72</b> (dalam-set) ke <b>0.52</b> (lintas-set). Asal set dapat ditebak "
        "dengan balanced accuracy <b>0.84</b>, sehingga sebagian skor 5-kelas bisa berasal dari pengenalan perangkat.", "bad"),
        unsafe_allow_html=True)

    a, b = st.columns(2)
    with a.container(border=True):
        card_title("Kesimpulan")
        st.markdown("""
- Model fitur ringkas (SVM, macro-F1 0.69) **lebih unggul** daripada DTW 1-NN dasar (0.58) pada lipatan 5-fold yang sama.
- DTW tetap berguna sebagai baseline yang mudah dijelaskan dan alat visualisasi pelurusan, tetapi bukan pengklasifikasi utama.
- Pita Sakoe–Chiba 640 ms (40 frame) sama baiknya dengan DTW penuh dan lebih cepat; membuang c0 menurunkan skor 0.09.
- CMVN merusak (macro-F1 turun ke 0.29). Tanpa normalisasi tampak terbaik (0.65) tetapi rawan mengenali perangkat.""")
    with b.container(border=True):
        card_title("Keterbatasan")
        st.markdown("""
- Kelas tidak seimbang dan kecil (extrahls hanya 19 klip), sehingga recall per kelas tidak stabil.
- Kelas terkait perangkat: extrahls/artifact hanya di Set A, extrastole hanya di Set B.
- Mungkin ada rekaman dari subjek yang sama; LOO bisa optimis.
- Model dan normalisasi dipilih pada data yang sama dengan evaluasi (tanpa set uji terpisah).
- Hanya 5 detik per klip, label dari nama file. **Eksplorasi, bukan alat diagnosis.**""")

    with st.container(border=True):
        card_title("Saran lanjutan")
        st.markdown("1. Cross-validation per subjek bila ID subjek tersedia.  2. Fitur interval S1–S2 dan DTW multivariat pada delta-MFCC.  "
                    "3. Bandingkan dengan CNN pada mel-spektrogram atau embedding pretrained.  4. Uji pada rekaman dari perangkat ketiga.")


# =============================================================================================
{PAGES[0]: page_overview, PAGES[1]: page_explorer, PAGES[2]: page_dtw, PAGES[3]: page_classify,
 PAGES[4]: page_results, PAGES[5]: page_summary}[page]()
