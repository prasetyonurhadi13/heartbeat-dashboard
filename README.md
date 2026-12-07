# CardioSound Lab — Dashboard Streamlit (Heartbeat MFCC + DTW)

Dashboard dari notebook `heartbeat_dtw_mfcc_revisi.ipynb`: jelajah & putar suara, laboratorium DTW,
klasifikasi (DTW k-NN + SVM) dengan klip tetangga yang bisa diputar, hasil notebook, dan executive summary.

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# siapkan dataset (pilih salah satu):
#  a) ekstrak Kaggle "kinguistics/heartbeat-sounds" ke ./data  (harus ada data/set_a dan data/set_b)
#  b) export HEARTBEAT_DIR=/path/ke/dataset
#  c) biarkan kosong: diunduh otomatis via kagglehub (perlu kredensial Kaggle bila diminta)
streamlit run app.py
```
Halaman *Hasil Notebook* dan *Executive Summary* bisa dibuka tanpa dataset.

## Struktur
| File | Isi |
|---|---|
| `app.py` | halaman dashboard |
| `core.py` | preprocessing, MFCC, DTW (numba), fitur ringkas |
| `theme.py` | CSS tema gelap + komponen kartu |
| `results_data.py` | angka hasil run notebook (ubah bila notebook dijalankan ulang) |
| `.streamlit/config.toml` | tema dan batas upload |

## Catatan
- Pertama kali membuka halaman data, fitur 179 klip dihitung (±10 dtk, di-cache). Matriks jarak DTW penuh (±30 dtk)
  hanya dihitung bila tombolnya ditekan, lalu disimpan di `.cache/`.
- Deploy ke Streamlit Community Cloud: unggah folder ini ke GitHub, dan sediakan dataset (mis. via kagglehub + secrets Kaggle).
- Eksplorasi akademik, bukan alat diagnosis.
