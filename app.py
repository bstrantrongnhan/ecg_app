import streamlit as st
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
import os
import numpy as np

# 1. Cấu hình trang
st.set_page_config(
    page_title="ECG Viewer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .info-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    .ai-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 12px;
        color: white;
    }
    .stSelectbox label {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🏥 Ứng dụng Phân tích & Hiển thị ECG</h1>', unsafe_allow_html=True)
st.markdown("**Visualize and analyze ECG signals from the PTB-XL database**")
st.divider()

# 2. Hàm load dữ liệu (có cache để chạy nhanh hơn)
@st.cache_data
def load_data():
    """Load ECG database with caching for better performance"""
    df = pd.read_csv("data/ptbxl_database.csv", index_col='ecg_id')
    return df

# Kiểm tra xem dữ liệu có tồn tại không
if not os.path.exists("data/ptbxl_database.csv"):
    st.error("❌ Không tìm thấy file dữ liệu!")
    st.info("""
    **Hướng dẫn:**
    1. Tải dataset PTB-XL từ [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)
    2. Copy file `ptbxl_database.csv` vào thư mục `data/`
    3. Copy thư mục `records100` hoặc `records500` vào thư mục `data/`
    """)
    st.stop()

# Load data
data = load_data()

# 3. Sidebar: Chọn bệnh nhân/bản ghi
with st.sidebar:
    st.header("🔍 Chọn bản ghi ECG")
    
    # Search/Filter options
    search_mode = st.radio(
        "Chế độ tìm kiếm:",
        ["Theo ID", "Theo tuổi", "Theo giới tính"],
        horizontal=True
    )
    
    if search_mode == "Theo ID":
        selected_id = st.selectbox(
            "Chọn ID bản ghi ECG:",
            options=data.index,
            format_func=lambda x: f"ECG #{x}"
        )
    elif search_mode == "Theo tuổi":
        age_range = st.slider("Khoảng tuổi:", 0, 100, (30, 60))
        filtered_data = data[(data['age'] >= age_range[0]) & (data['age'] <= age_range[1])]
        if len(filtered_data) > 0:
            selected_id = st.selectbox(
                "Chọn ID bản ghi ECG:",
                options=filtered_data.index,
                format_func=lambda x: f"ECG #{x} (Tuổi: {data.loc[x, 'age']})"
            )
        else:
            st.warning("Không tìm thấy bản ghi trong khoảng tuổi này")
            st.stop()
    else:  # Theo giới tính
        gender = st.radio("Giới tính:", ["Nam", "Nữ"], horizontal=True)
        gender_code = 0 if gender == "Nam" else 1
        filtered_data = data[data['sex'] == gender_code]
        selected_id = st.selectbox(
            "Chọn ID bản ghi ECG:",
            options=filtered_data.index,
            format_func=lambda x: f"ECG #{x} (Tuổi: {data.loc[x, 'age']})"
        )
    
    st.divider()
    
    # Hiển thị thông tin bệnh nhân
    record_info = data.loc[selected_id]
    
    st.subheader("📋 Thông tin bệnh nhân")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Tuổi", f"{record_info['age']:.0f}")
    with col2:
        gender_text = "Nam 👨" if record_info['sex'] == 0 else "Nữ 👩"
        st.metric("Giới tính", gender_text)
    
    st.markdown("**Chẩn đoán SCP:**")
    st.code(record_info['scp_codes'], language=None)
    
    # Additional info
    with st.expander("📊 Thông tin thêm"):
        st.write(f"**Report:** {record_info.get('report', 'N/A')}")
        st.write(f"**Recording date:** {record_info.get('recording_date', 'N/A')}")
        if 'validated_by' in record_info:
            st.write(f"**Validated by:** {record_info['validated_by']}")

# --- AI MODEL LOADING (Lazy load - chỉ load khi có file model) ---
MODEL_PATH = "models/ecg_model.h5"
LABEL_NAMES = ['NORM', 'IMI', 'NDT', 'ASMI', 'LVH']

# Việt hóa tên các loại bệnh
LABEL_MAP_VN = {
    'NORM': 'Bình thường (Normal)',
    'IMI': 'Nhồi máu cơ tim thành dưới (IMI)',
    'NDT': 'Thay đổi ST-T không đặc hiệu (NDT)',
    'ASMI': 'Nhồi máu thành trước vách (ASMI)',
    'LVH': 'Phì đại thất trái (LVH)'
}

@st.cache_resource
def load_ai_model():
    """Load AI model only when file exists - Lazy loading to avoid TensorFlow overhead"""
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as tf
            return tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            st.warning(f"Không thể load model: {e}")
            return None
    return None

def run_ai_inference(model, signals):
    """Run AI inference on the 12-lead signal"""
    try:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        signal_scaled = scaler.fit_transform(signals)
        segments = signal_scaled.reshape(5, 200, 12)
        preds = model.predict(segments, verbose=0)
        return np.mean(preds, axis=0)
    except Exception as e:
        return str(e)

# 4. Main content - Xử lý và Vẽ biểu đồ
col_main, col_info = st.columns([3, 1])

with col_main:
    # Lấy đường dẫn file
    base_path = "data/"
    
    # Try high resolution first, fall back to low resolution
    filename = record_info.get('filename_hr', record_info.get('filename_lr', None))
    
    if filename is None:
        st.error("Không tìm thấy đường dẫn file tín hiệu trong database")
        st.stop()
    
    full_path = os.path.join(base_path, filename)
    
    try:
        # Đọc tín hiệu
        signals, metadata = wfdb.rdsamp(full_path)
        
        st.subheader(f"📈 Biểu đồ tín hiệu ECG - ID: {selected_id}")
        
        # --- AI SECTION ---
        if os.path.exists(MODEL_PATH):
            with st.container(border=True):
                st.markdown("### 🤖 AI Diagnosis")
                st.caption("Model được train trên Colab và tải về thư mục `models/`")
                
                if st.button("🚀 Chạy phân tích AI", type="primary"):
                    with st.spinner("Đang load model và phân tích..."):
                        model = load_ai_model()
                        if model:
                            results = run_ai_inference(model, signals)
                            if isinstance(results, str):
                                st.error(f"Lỗi: {results}")
                            else:
                                ai_col1, ai_col2 = st.columns([1, 2])
                                with ai_col1:
                                    predicted_idx = np.argmax(results)
                                    original_label = LABEL_NAMES[predicted_idx]
                                    vn_label = LABEL_MAP_VN.get(original_label, original_label)
                                    st.success(f"**Kết quả:** {vn_label}")
                                    st.metric("Độ tin cậy", f"{results[predicted_idx]*100:.1f}%")
                                with ai_col2:
                                    # Simple bar chart with VI names
                                    vn_names = [LABEL_MAP_VN.get(name, name) for name in LABEL_NAMES]
                                    chart_df = pd.DataFrame({
                                        'Loại chẩn đoán': vn_names,
                                        'Xác suất': results
                                    })
                                    st.bar_chart(chart_df.set_index('Loại chẩn đoán'))
                        else:
                            st.error("Không thể load model AI")
        else:
            st.info("""
            💡 **Để kích hoạt AI Diagnosis:**
            1. Train model trên Google Colab (dùng file `MLECG_optimized.ipynb`)
            2. Tải file `best_ecg_model.h5` về máy
            3. Copy vào thư mục `ecg_app/models/ecg_model.h5`
            4. Refresh trang này
            """)

        # Options row
        opt_col1, opt_col2, opt_col3 = st.columns([2, 2, 1])
        
        with opt_col1:
            lead_name = st.selectbox(
                "Chọn chuyển đạo (Lead):",
                metadata['sig_name'],
                help="Chọn chuyển đạo ECG để hiển thị",
                key="lead_select"
            )
        
        with opt_col2:
            total_samples = len(signals)
            duration_sec = total_samples / metadata['fs']
            time_range = st.slider(
                "Khoảng thời gian (giây):",
                0.0, duration_sec,
                (0.0, min(5.0, duration_sec)),
                step=0.1,
                key="time_slider"
            )
        
        with opt_col3:
            show_grid = st.checkbox("Hiện lưới", value=True, key="grid_check")
        
        lead_index = metadata['sig_name'].index(lead_name)
        
        # Calculate sample range
        start_sample = int(time_range[0] * metadata['fs'])
        end_sample = int(time_range[1] * metadata['fs'])
        
        # Create time array
        time_array = [i / metadata['fs'] for i in range(start_sample, end_sample)]
        signal_slice = signals[start_sample:end_sample, lead_index]
        
        # Vẽ biểu đồ bằng Matplotlib
        fig, ax = plt.subplots(figsize=(15, 4))
        
        # ECG-style plot
        ax.plot(time_array, signal_slice, color='#1f77b4', linewidth=0.8)
        ax.fill_between(time_array, signal_slice, alpha=0.1, color='#1f77b4')
        
        ax.set_title(f"Tín hiệu chuyển đạo {lead_name}", fontsize=14, fontweight='bold')
        ax.set_xlabel("Thời gian (giây)", fontsize=12)
        ax.set_ylabel("Biên độ (mV)", fontsize=12)
        
        if show_grid:
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # Multi-lead view option
        if st.checkbox("🔬 Xem tất cả các chuyển đạo", key="multi_lead_check"):
            st.subheader("Tất cả các chuyển đạo")
            
            num_leads = len(metadata['sig_name'])
            fig_multi, axes = plt.subplots(num_leads, 1, figsize=(15, 2*num_leads), sharex=True)
            
            if num_leads == 1:
                axes = [axes]
            
            for i, (ax, name) in enumerate(zip(axes, metadata['sig_name'])):
                ax.plot(time_array, signals[start_sample:end_sample, i], 
                       color='#1f77b4', linewidth=0.6)
                ax.set_ylabel(name, fontsize=10)
                ax.grid(True, alpha=0.2)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
            
            axes[-1].set_xlabel("Thời gian (giây)", fontsize=12)
            plt.tight_layout()
            st.pyplot(fig_multi)
            plt.close(fig_multi)

    except FileNotFoundError:
        st.error(f"❌ Không tìm thấy file tín hiệu: `{full_path}`")
        st.info("""
        **Gợi ý:**
        - Đảm bảo bạn đã tải thư mục `records100` hoặc `records500` về máy
        - Đặt đúng cấu trúc thư mục trong `data/`
        - Kiểm tra đường dẫn file trong database
        """)
    except Exception as e:
        st.error(f"❌ Lỗi khi đọc file tín hiệu: {e}")
        st.info("Hãy đảm bảo các file `.dat` và `.hea` nằm cùng thư mục với đường dẫn chính xác.")

with col_info:
    st.subheader("📊 Thông số kỹ thuật")
    
    try:
        if 'metadata' in dir():
            st.markdown(f"""
            <div class="metric-card">
                <strong>Tần số lấy mẫu:</strong> {metadata['fs']} Hz<br>
                <strong>Số chuyển đạo:</strong> {len(metadata['sig_name'])}<br>
                <strong>Số mẫu:</strong> {len(signals):,}<br>
                <strong>Thời lượng:</strong> {len(signals)/metadata['fs']:.1f}s
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("**Các chuyển đạo:**")
            for sig in metadata['sig_name']:
                st.markdown(f"- {sig}")
    except:
        st.info("Chọn bản ghi ECG để xem thông số")


# Hiển thị metadata thô nếu muốn xem thêm
with st.expander("🔧 Xem thông tin kỹ thuật đầy đủ (Metadata)"):
    try:
        if 'metadata' in dir():
            st.json(metadata)
    except:
        st.info("Không có metadata để hiển thị")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🏥 ECG Viewer App | Built with Streamlit</p>
    <p style="font-size: 0.8rem;">Data source: PTB-XL ECG Database</p>
</div>
""", unsafe_allow_html=True)
