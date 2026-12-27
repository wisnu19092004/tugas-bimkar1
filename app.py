import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Prediksi Retur Pesanan E-Commerce",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model_return.joblib")
    metadata = joblib.load("model_metadata.joblib")
    return model, metadata

model, meta = load_artifacts()

st.title("📦 Prediksi Pengajuan Retur Pesanan E-Commerce")
st.markdown(
    f"Aplikasi ini memprediksi kemungkinan suatu pesanan **diajukan retur (`1`)** "
    f"atau **tidak diretur (`0`)** menggunakan model terbaik: **{meta['model_name']} (Tuned)**."
)

# Label yang lebih rapi untuk form input
LABELS = {
    "customer_city": "Kota Pelanggan",
    "product_weight_kg": "Berat Produk (kg)",
    "customer_segment": "Segmen Pelanggan",
    "order_priority": "Prioritas Pesanan",
    "delivery_status": "Status Pengiriman",
    "package_size": "Ukuran Paket",
    "product_category": "Kategori Produk",
    "account_age_months": "Usia Akun (bulan)",
    "order_value_band": "Rentang Nilai Pesanan (USD)",
    "payment_method": "Metode Pembayaran",
    "promised_delivery_days": "Estimasi Pengiriman (hari)",
    "warehouse_processing_hours": "Waktu Proses Gudang (jam)",
    "shipping_method": "Metode Pengiriman",
    "customer_rating": "Rating Pelanggan (1–5)",
    "delivery_attempts": "Jumlah Percobaan Pengiriman",
    "survey_satisfaction_score": "Skor Kepuasan Survei (1–10)",
    "order_amount_hike_pct": "Kenaikan Nilai Pesanan (%)",
    "support_contact_count": "Jumlah Kontak CS",
    "locker_distance_km": "Jarak ke Loker (km)",
    "preferred_contact_channel": "Saluran Komunikasi Pilihan",
    "estimated_monthly_spend_usd": "Estimasi Belanja Bulanan (USD)",
}

# Tab utama
tab_pred, tab_info = st.tabs(["🔮 Prediksi Pesanan", "📊 Informasi & Fitur Penting"])

with tab_pred:
    st.subheader("Masukkan Data Pesanan")
    input_data = {}

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Fitur Numerik")
            for col in meta["num_cols"]:
                label = LABELS.get(col, col)
                min_v, max_v = meta["num_ranges"][col]
                default_v = meta["num_defaults"][col]
                if col == "customer_rating":
                    input_data[col] = st.slider(label, 1.0, 5.0, float(round(default_v)), 1.0)
                elif col in ["support_contact_count", "delivery_attempts", "promised_delivery_days"]:
                    input_data[col] = st.number_input(
                        label, min_value=float(min_v), max_value=float(max_v),
                        value=float(round(default_v)), step=1.0
                    )
                else:
                    input_data[col] = st.number_input(
                        label, min_value=float(min_v), max_value=float(max_v),
                        value=float(round(default_v, 2))
                    )

        with col2:
            st.markdown("#### Fitur Kategorikal")
            for col in meta["cat_cols"]:
                label = LABELS.get(col, col)
                options = meta["cat_options"][col]
                input_data[col] = st.selectbox(label, options)

        submitted = st.form_submit_button("Prediksi Sekarang", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([input_data])

        # Clipping outlier warehouse_processing_hours sesuai data latih
        if "warehouse_processing_hours" in input_df.columns:
            input_df["warehouse_processing_hours"] = input_df["warehouse_processing_hours"].clip(
                upper=meta["upper_wh_clip"]
            )

        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        prob_return = proba[1] * 100
        prob_no_return = proba[0] * 100

        st.divider()
        st.subheader("Hasil Prediksi")

        c1, c2, c3 = st.columns(3)
        with c1:
            if pred == 1:
                st.error("⚠️ **BERPOTENSI RETUR (1)**")
            else:
                st.success("✅ **TIDAK RETUR (0)**")
        with c2:
            st.metric("Probabilitas Retur", f"{prob_return:.1f}%")
        with c3:
            st.metric("Probabilitas Tidak Retur", f"{prob_no_return:.1f}%")

        st.progress(int(round(prob_return)))

        if pred == 1:
            st.info(
                "**Rekomendasi:** Periksa kembali kualitas kemasan/produk sebelum pengiriman "
                "atau prioritaskan tindak lanjut layanan pelanggan."
            )
        else:
            st.info(
                "**Rekomendasi:** Pesanan memiliki risiko retur rendah dan dapat diproses "
                "sesuai alur pengiriman standar."
            )

with tab_info:
    st.subheader("Tentang Model")
    st.write(
        f"- **Model Terpilih:** `{meta['model_name']}` (hasil *Hyperparameter Tuning* dengan `StratifiedKFold`)\n"
        f"- **Jumlah Fitur Input:** {len(meta['num_cols'])} numerik + {len(meta['cat_cols'])} kategorikal\n"
        f"- **Pencegahan Data Leakage:** Kolom `return_reason`, `order_id`, `product_certification`, "
        f"`order_date`, dan `origin_zone_code` telah dihapus sebelum pelatihan. "
        f"Imputasi, scaling, dan encoding dibungkus di dalam `Pipeline`."
    )

    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        st.subheader("Top 15 Fitur Paling Berpengaruh")
        feat_names = model.named_steps["prep"].get_feature_names_out()
        fi = pd.Series(clf.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(8, 5))
        fi.sort_values().plot(kind="barh", ax=ax, color="#2b6cb0")
        ax.set_title("Feature Importance")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        st.pyplot(fig)