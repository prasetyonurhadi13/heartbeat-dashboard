"""Angka hasil run notebook (heartbeat_dtw_mfcc_revisi.ipynb, SEED=42, subset 179 klip).
Disalin apa adanya dari output notebook. Jika notebook dijalankan ulang dengan parameter lain,
perbarui nilai di file ini."""
import pandas as pd

CLASSES = ["normal", "murmur", "extrahls", "extrastole", "artifact"]

HEADLINE = dict(
    n_total=832, n_labeled=585, n_subset=179, chance_bal=0.20,
    best_bal=0.720, best_name="SVM (RBF) + semua fitur",
    dtw_bal=0.574, dtw_f1=0.587, ratio=1.048, within=18.386, between=19.269,
)

# Perbandingan metode (urut menurun macro-F1) ---------------------------------------------
METHODS = pd.DataFrame([
    ("SVM (RBF) + semua fitur",        "5-fold", 0.687, 0.720, 0.688),
    ("SVM (RBF) + MFCC mean+std",      "5-fold", 0.665, 0.694, 0.665),
    ("Random Forest + semua fitur",    "5-fold", 0.648, 0.685, 0.665),
    ("DTW 1-NN, tanpa normalisasi",    "5-fold", 0.626, 0.643, 0.645),
    ("DTW 1-NN (LOO)",                 "LOO",    0.598, 0.574, 0.587),
    ("DTW 1-NN (5-fold)",              "5-fold", 0.598, 0.574, 0.584),
    ("Statistik MFCC 1-NN (LOO)",      "LOO",    0.553, 0.572, 0.576),
    ("DTW 3-NN (LOO)",                 "LOO",    0.592, 0.569, 0.572),
    ("DTW 5-NN (LOO)",                 "LOO",    0.564, 0.533, 0.531),
    ("DTW template K=3",               "5-fold", 0.447, 0.428, 0.425),
    ("DTW template K=1",               "5-fold", 0.391, 0.372, 0.361),
    ("Lock-step Euclidean 1-NN",       "LOO",    0.274, 0.245, 0.213),
    ("Euclid-interpolasi 1-NN (W12)",  "LOO",    0.268, 0.240, 0.193),
    ("Tebak mayoritas",                "-",      0.223, 0.200, 0.073),
], columns=["metode", "protokol", "accuracy", "balanced_acc", "macro_f1"])

BOOTSTRAP = pd.DataFrame([
    ("Lock-step",                0.374, 0.283, 0.459, "DTW lebih baik"),
    ("Euclid-interpolasi (W12)", 0.394, 0.302, 0.474, "DTW lebih baik"),
    ("Statistik MFCC",           0.011, -0.080, 0.098, "tidak berbeda nyata"),
], columns=["pembanding", "selisih_macroF1", "CI95_bawah", "CI95_atas", "kesimpulan"])

W12 = pd.DataFrame([
    ("1-NN Euclid (interpolasi linear)", "0.209 ± 0.034", "0.201 ± 0.023", "0.112 ± 0.033"),
    ("1-NN DTW",                         "0.315 ± 0.066", "0.325 ± 0.055", "0.291 ± 0.065"),
], columns=["metode", "accuracy", "balanced_acc", "macro_f1"])

# Confusion matrix DTW 1-NN (LOO): baris = asli, kolom = prediksi ---------------------------
CONF_DTW = pd.DataFrame(
    [[19, 4, 2, 13, 2],
     [1, 27, 0, 8, 4],
     [3, 3, 7, 5, 1],
     [12, 3, 0, 25, 0],
     [5, 2, 1, 3, 29]],
    index=CLASSES, columns=CLASSES)

REPORT_DTW = pd.DataFrame(
    [(0.475, 0.475, 0.475, 40), (0.692, 0.675, 0.684, 40), (0.700, 0.368, 0.483, 19),
     (0.463, 0.625, 0.532, 40), (0.806, 0.725, 0.763, 40)],
    index=CLASSES, columns=["precision", "recall", "f1", "support"])

REPORT_SVM = pd.DataFrame(
    [(0.471, 0.200, 0.281, 40), (0.828, 0.600, 0.696, 40), (0.792, 1.000, 0.884, 19),
     (0.486, 0.850, 0.618, 40), (0.974, 0.950, 0.962, 40)],
    index=CLASSES, columns=["precision", "recall", "f1", "support"])

# Intra-kelas vs antar-kelas ------------------------------------------------------------
# (hasil notebook hanya melaporkan rata-rata keseluruhan)
DIST = dict(within=18.386, between=19.269, ratio=1.048)

# Eksperimen sensitivitas (subset 20 klip/kelas) -------------------------------------------
BAND = pd.DataFrame([
    ("penuh", None, 9.17, 0.505, 0.511), ("40", 640, 5.25, 0.515, 0.523),
    ("20", 320, 5.25, 0.505, 0.514), ("10", 160, 6.31, 0.495, 0.492), ("5", 80, 4.83, 0.394, 0.391),
], columns=["radius_frame", "radius_ms", "waktu_detik", "balanced_acc", "macro_f1"])

FEATURES = pd.DataFrame([
    ("MFCC 13 (dengan c0) — dasar", 13, 0.505, 0.511), ("MFCC 12 (tanpa c0)", 12, 0.434, 0.418),
    ("MFCC 13 + delta", 26, 0.494, 0.497), ("MFCC 20", 20, 0.505, 0.513),
], columns=["fitur", "dimensi", "balanced_acc", "macro_f1"])

NORM = pd.DataFrame([
    ("CMN per klip (dasar)",   0.574, 0.587, 0.574, 0.584),
    ("CMVN per klip",          0.271, 0.197, 0.326, 0.287),
    ("Z-score global",         0.612, 0.622, 0.596, 0.612),
    ("Mentah (tanpa normalisasi)", 0.679, 0.673, 0.643, 0.645),
], columns=["normalisasi", "balAcc_LOO", "macroF1_LOO", "balAcc_5fold", "macroF1_5fold"])

# Generalisasi antar set (normal vs murmur) ---------------------------------------------
CROSS = pd.DataFrame([
    ("Dalam Set A (LOO)", 65, 0.677, 0.676, 0.676), ("Dalam Set B (LOO)", 80, 0.762, 0.762, 0.762),
    ("Lintas A → B", 80, 0.475, 0.475, 0.475), ("Lintas B → A", 65, 0.569, 0.568, 0.568),
], columns=["skenario", "n_uji", "accuracy", "balanced_acc", "macro_f1"])

SET_GUESS = dict(acc=0.855, bal=0.843, majority=0.575)

WITHIN_SET = pd.DataFrame([
    ("set_a", 76, "artifact, extrahls, murmur, normal", 0.526, 0.750, 0.576, 0.563),
    ("set_b", 103, "extrastole, murmur, normal", 0.388, 0.621, 0.624, 0.634),
], columns=["set", "n", "kelas", "mayoritas_acc", "accuracy", "balanced_acc", "macro_f1"])

CLUSTER = dict(ari=0.000, nmi=0.059, purity=0.257)

# Durasi & distribusi dari EDA ------------------------------------------------------------
LABEL_BY_SET = pd.DataFrame(
    {"set_a": [31, 34, 19, 0, 40, 52], "set_b": [320, 95, 0, 46, 0, 195]},
    index=["normal", "murmur", "extrahls", "extrastole", "artifact", "unlabelled"])
