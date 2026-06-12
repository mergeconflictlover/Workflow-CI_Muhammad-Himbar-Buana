# Workflow CI - Telco Customer Churn Model Retraining

Repositori ini berisi workflow otomatisasi pelatihan ulang (*retraining*), pelacakan eksperimen (*experiment tracking*), pendaftaran model (*model registry*), dan pembuatan container model untuk proyek **Telco Customer Churn** milik **Muhammad Himbar Buana** (username: `mergeconflictlover`).

Proyek ini telah menerapkan integrasi tingkat lanjut (**Advanced Level**) dengan **MLflow**, **DagsHub**, **Docker Hub**, dan **GitHub Actions** untuk mewujudkan pipeline MLOps yang dinamis dan otomatis.

## 📂 Struktur Repositori

```text
├── .github/workflows
│   └── retrain.yml            # Pipeline GitHub Actions untuk melatih ulang model secara otomatis
├── mlflow.db                  # Database pencatatan metadata MLflow lokal
├── mlruns                     # Direktori penyimpanan metadata run MLflow lokal
└── MLProject
    ├── MLProject              # Berkas definisi MLflow Project
    ├── conda.yaml             # Spesifikasi lingkungan conda proyek
    ├── modelling.py           # Skrip pelatihan baseline model (dengan autolog)
    ├── docker_hub.txt         # Tautan menuju repositori Docker Hub target
    ├── telco_customer_churn_preprocessing.csv  # Dataset preprocessed yang digunakan untuk pelatihan
    └── model                  # Hasil model terdaftar (saved model artifact) yang di-update otomatis
```

## ⚙️ Alur Kerja CI/CD (Continuous Integration / Deployment)

Ketika terjadi perubahan kode atau data pada cabang `main`, **GitHub Actions** (`.github/workflows/retrain.yml`) akan menjalankan pipeline otomatis dengan langkah-langkah berikut:

1. **Setup Environment**: Mengatur runtime Python 3.12 dan memasang dependensi.
2. **Koneksi DagsHub & MLflow**: Mengaktifkan *online tracking* untuk mencatat parameter, metrik, dan model secara remote ke repositori DagsHub Himbar.
3. **Model Retraining**: Menjalankan MLflow Project (`mlflow run MLProject ...`) untuk melatih model klasifikasi baru (Random Forest).
4. **Commit & Push Artefak**: Secara otomatis melakukan commit dan push balik hasil model terbaru di direktori `MLProject/model/` ke GitHub agar ter-track di version control.
5. **Docker Build & Push**: Mengemas model terbaru ke dalam image Docker (`himbarbuana/telco-churn-model:latest`) menggunakan utilitas MLflow, lalu mendorongnya (*push*) ke **Docker Hub** untuk siap dideploy sebagai REST API microservice.

## 🛠️ Langkah Menjalankan Proyek secara Lokal

### Prerequisites
Pastikan Anda sudah menginstal conda/miniconda atau memasang dependensi melalui virtual environment.

### Menjalankan MLflow Project
Untuk melatih model secara lokal menggunakan parameter default:
```bash
mlflow run MLProject --env-manager=local
```

Untuk melatih model dengan parameter kustom:
```bash
mlflow run MLProject --env-manager=local -P random_state=100 -P n_estimators=150
```

### Membuka MLflow Dashboard Lokal
Untuk meninjau parameter, metrik, dan visualisasi artefak model secara lokal:
```bash
mlflow ui
```
Buka peramban di `http://127.0.0.1:5000` untuk berinteraksi dengan dashboard.
