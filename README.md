# DMAD-PDM — Thay đổi so với code của bài báo: Thêm `requirements.txt` và `test_ped2_streamlit.py`

## Mục đích
Thêm hỗ trợ chạy demo kiểm thử Ped2 bằng Streamlit và cung cấp danh sách phụ thuộc để dễ cài đặt.

## Files thêm
- [DMAD-PDM/requirements.txt](DMAD-PDM/requirements.txt)
- [DMAD-PDM/test_ped2_streamlit.py](DMAD-PDM/test_ped2_streamlit.py)

## Các file chính được `test_ped2_streamlit.py` sử dụng
- Mô hình: [DMAD-PDM/model/final_future_prediction_ped2.py](DMAD-PDM/model/final_future_prediction_ped2.py) (lớp `convAE`)
- Checkpoint mặc định: `pdm/ped2.pth`
- Dữ liệu mặc định (frames): `dataset/ped2/testing/frames`
- Ground-truth (tuỳ chọn): `dataset/ped2/ped2.mat`
- Thư viện Python (theo danh sách trong `requirements.txt`): `numpy`, `torch`, `torchvision`, `opencv-python`, `scikit-learn`, `tqdm`, `streamlit`, `matplotlib`, `scipy`, `Pillow`, `pandas`

## Hướng dẫn nhanh
1. Cài phụ thuộc:
```bash
pip install -r DMAD-PDM/requirements.txt
```

2. Chạy demo Streamlit:
```bash
streamlit run DMAD-PDM/test_ped2_streamlit.py
```

3. Trong giao diện sidebar của app:
- Chỉnh Dataset frames parent folder nếu frames không nằm ở đường dẫn mặc định.
- Chọn checkpoint model (pdm/ped2.pth) nếu có.
- (Tùy chọn) Chỉ định ped2.mat để tính AUC frame-level.
