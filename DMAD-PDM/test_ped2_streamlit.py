import os
import re
import numpy as np
import cv2
import torch
import streamlit as st
from scipy.io import loadmat
from PIL import Image
from sklearn.metrics import roc_auc_score
from model.final_future_prediction_ped2 import convAE

st.set_page_config(layout="wide", page_title="Ped2 Anomaly Demo")
st.title("Ped2 — Anomaly Detection Demo")

ROOT = os.path.abspath(os.getcwd())
DEFAULT_DATASET = os.path.join(ROOT, "dataset", "ped2", "testing", "frames")
DEFAULT_MODEL = os.path.join(ROOT, "pdm", "ped2.pth")
DEFAULT_MAT = os.path.join(ROOT, "dataset", "ped2", "ped2.mat")

# Sidebar controls
st.sidebar.header("Settings")
dataset_dir = st.sidebar.text_input("Dataset frames parent folder", DEFAULT_DATASET)
model_path = st.sidebar.text_input("Model checkpoint (.pth)", DEFAULT_MODEL)
mat_path = st.sidebar.text_input("ped2.mat (optional)", DEFAULT_MAT)
video = st.sidebar.selectbox("Select video", sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]) if os.path.isdir(dataset_dir) else [])
t_length = st.sidebar.number_input("t_length (frames)", value=5, min_value=2, step=1)
H = st.sidebar.number_input("Resize height", value=256, min_value=1)
W = st.sidebar.number_input("Resize width", value=256, min_value=1)
run_btn = st.sidebar.button("Run full eval for selected video")

# GPU selection UI
use_gpu = st.sidebar.checkbox("Enable GPU (if available)", value=True)
gpu_name = ""
if use_gpu and torch.cuda.is_available():
    try:
        n_cuda = torch.cuda.device_count()
    except Exception:
        n_cuda = 0
    gpu_choices = [str(i) for i in range(max(1, n_cuda))]
    gpu_sel = st.sidebar.selectbox("GPU id", gpu_choices, index=0)
    device_str = f"cuda:{gpu_sel}"
    try:
        gpu_name = torch.cuda.get_device_name(int(gpu_sel))
    except Exception:
        gpu_name = ""
else:
    device_str = "cpu"

device = torch.device(device_str)
st.sidebar.write(f"Device: {device_str}")
if device_str.startswith("cuda") and gpu_name:
    st.sidebar.write(f"GPU: {gpu_name}")

# Helpers
def load_imgs_sorted(folder):
    if not os.path.isdir(folder):
        return []
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.png','.bmp','.jpeg'))]
    def num_key(name):
        m = re.findall(r'\d+', name)
        return int(m[-1]) if m else float('inf')
    files.sort(key=num_key)
    return [os.path.join(folder, f) for f in files]

def imread_unicode_rgb(path):
    if not os.path.exists(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size > 0:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                if img.ndim == 2:
                    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    try:
        with open(path, "rb") as f:
            img_p = Image.open(f).convert("RGB")
            return np.array(img_p)
    except Exception:
        pass
    try:
        img = cv2.imread(path)
        if img is None:
            return None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None

def preprocess_for_model(img_paths, H, W):
    frames = []
    for p in img_paths:
        im = imread_unicode_rgb(p)
        if im is None:
            return None
        if (im.shape[0], im.shape[1]) != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
        im = im.astype(np.float32) / 255.0
        im = np.transpose(im, (2,0,1))
        frames.append(im)
    inp = np.concatenate(frames, axis=0)[None, ...]
    return torch.from_numpy(inp).to(device)

def parse_ped2_mat(mat_path, video_name, t_length, n_frames):
    if not os.path.exists(mat_path):
        return None
    try:
        m = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    except Exception:
        return None
    if "gt" in m:
        gt = m["gt"]
        try:
            vid_idx = int(video_name) - 1
            arr = np.array(gt[vid_idx]).astype(int).ravel()
            pred_len = max(0, n_frames - (t_length - 1))
            mask = np.zeros(pred_len, dtype=int)
            for g in arr:
                fi0 = int(g) - 1
                pred_idx = fi0 - (t_length - 1)
                if 0 <= pred_idx < pred_len:
                    mask[pred_idx] = 1
            return mask
        except Exception:
            return None
    return None

@st.cache_resource
def load_model_cached(model_path, t_length, device_str):
    model = convAE(n_channel=3, t_length=t_length, memory_size=200, memory_dim=256)
    try:
        device_loc = torch.device(device_str)
    except Exception:
        device_loc = torch.device("cpu")
    if os.path.exists(model_path):
        try:
            state = torch.load(model_path, map_location=device_loc)
            if isinstance(state, dict) and 'state_dict' in state:
                model.load_state_dict(state['state_dict'], strict=False)
            else:
                try:
                    model.load_state_dict(state, strict=False)
                except Exception:
                    pass
        except Exception:
            pass
    model.to(device_loc)
    model.eval()
    return model

# Main flow
if not os.path.isdir(dataset_dir):
    st.error("Dataset folder not found.")
    st.stop()

if run_btn:
    if not video:
        st.error("Select a video first.")
        st.stop()

    folder = os.path.join(dataset_dir, video)
    frame_paths = load_imgs_sorted(folder)
    if len(frame_paths) == 0:
        st.error("No frames found.")
        st.stop()

    st.info(f"Running inference on video {video} ({len(frame_paths)} frames).")
    model = load_model_cached(model_path, int(t_length), device_str)

    total_preds = max(0, len(frame_paths) - (t_length - 1))
    scores = []
    preds_rgb = []
    gts_rgb = []
    pbar = st.progress(0)
    for i in range(0, len(frame_paths) - (t_length - 1)):
        in_paths = frame_paths[i:i + (t_length - 1)]
        gt_path = frame_paths[i + (t_length - 1)]
        inp = preprocess_for_model(in_paths, H, W)
        if inp is None:
            scores.append(np.nan); preds_rgb.append(None); gts_rgb.append(None)
            pbar.progress(int((i+1)/max(1,total_preds)*100))
            continue
        with torch.no_grad():
            out = model(inp, test=True)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            pred_np = pred.detach().cpu().numpy()[0].transpose(1,2,0)
            pred_np = np.clip(pred_np, 0, 1)
        gt_im = imread_unicode_rgb(gt_path)
        if gt_im is None:
            scores.append(np.nan); preds_rgb.append((pred_np*255).astype(np.uint8)); gts_rgb.append(None)
        else:
            if (gt_im.shape[0], gt_im.shape[1]) != (H, W):
                gt_im = cv2.resize(gt_im, (W, H), interpolation=cv2.INTER_LINEAR)
            gt_np = gt_im.astype(np.float32)/255.0
            mse = float(((pred_np - gt_np)**2).mean())
            scores.append(mse)
            preds_rgb.append((pred_np*255).astype(np.uint8))
            gts_rgb.append((gt_np*255).astype(np.uint8))
        pbar.progress(int((i+1)/max(1,total_preds)*100))

    scores = np.array(scores)
    label_mask = parse_ped2_mat(mat_path, video, int(t_length), len(frame_paths))

    # Quantitative results
    st.header("Quantitative results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predictions", f"{scores.size}")
    valid = ~np.isnan(scores)
    mean_mse = float(np.nanmean(scores)) if valid.sum()>0 else float("nan")
    median_mse = float(np.nanmedian(scores)) if valid.sum()>0 else float("nan")
    col2.metric("Mean MSE", f"{mean_mse:.6f}")
    col3.metric("Median MSE", f"{median_mse:.6f}")

    if label_mask is not None and label_mask.size == scores.size:
        try:
            auc = roc_auc_score(label_mask, np.nan_to_num(scores, nan=0.0))
            st.success(f"Frame-level AUC: {auc*100:.4f}%")
            st.write(f"Anomaly frames (label): {np.where(label_mask==1)[0].tolist()}")
        except Exception as e:
            st.warning(f"AUC compute failed: {e}")
    else:
        st.info("Labels not loaded or length mismatch; AUC not computed.")

    # Table and plot
    st.subheader("Scores table (first 200 rows)")
    import pandas as pd
    df = pd.DataFrame({"pred_idx": np.arange(scores.size), "mse": np.nan_to_num(scores, nan=np.nan)})
    if label_mask is not None and label_mask.size == scores.size:
        df["label"] = label_mask
    else:
        df["label"] = 0
    st.dataframe(df.head(200))

    # MSE plot with anomalies highlighted
    st.subheader("MSE over time")
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10,3))
        x = np.arange(scores.size)
        ax.plot(x, scores, '-o', markersize=3, label='MSE')
        if label_mask is not None and label_mask.size == scores.size:
            ax.scatter(x[label_mask==1], scores[label_mask==1], color='red', s=30, label='Label anomaly', zorder=5)
        ax.set_xlabel("Prediction index")
        ax.set_ylabel("MSE")
        ax.legend()
        st.pyplot(fig)
    except Exception:
        st.line_chart(pd.Series(scores))

    # Qualitative: show GT / Pred / Error heatmap for top-K worst frames and labeled anomalies
    st.subheader("Qualitative results (GT | Pred | Error heatmap)")
    worst_k = st.slider("Top-K worst frames to show", min_value=1, max_value=min(20, scores.size) if scores.size>0 else 1, value=min(6, scores.size))
    worst_idxs = np.argsort(-np.nan_to_num(scores, nan=-1))[:worst_k]

    for idx in worst_idxs:
        pred_img = preds_rgb[idx]
        gt_img = gts_rgb[idx]
        caption = f"pred idx {idx} — MSE: {scores[idx]:.6f}" if not np.isnan(scores[idx]) else f"pred idx {idx} — MSE: N/A"
        is_label = bool(label_mask[idx]) if (label_mask is not None and idx < label_mask.size) else False

        c1, c2, c3 = st.columns([1,1,1])
        # GT
        if gt_img is None:
            c1.image(np.ones((H,W,3),dtype=np.uint8)*200, caption=f"GT {idx} (missing)")
        else:
            gt_show = gt_img.copy()
            if is_label:
                bgr = cv2.cvtColor(gt_show, cv2.COLOR_RGB2BGR)
                cv2.rectangle(bgr, (0,0),(bgr.shape[1]-1,bgr.shape[0]-1),(0,0,255),6)
                cv2.putText(bgr, "LABEL ANOMALY", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255),2)
                gt_show = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            c1.image(gt_show, caption=f"GT {idx}")

        # Pred
        if pred_img is None:
            c2.image(np.ones((H,W,3),dtype=np.uint8)*200, caption=f"Pred {idx} (missing)")
        else:
            pred_show = pred_img.copy()
            if is_label:
                bgr = cv2.cvtColor(pred_show, cv2.COLOR_RGB2BGR)
                cv2.rectangle(bgr, (0,0),(bgr.shape[1]-1,bgr.shape[0]-1),(0,0,255),6)
                cv2.putText(bgr, "LABEL ANOMALY", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255),2)
                pred_show = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            c2.image(pred_show, caption=caption)

        # Error heatmap
        if (gt_img is None) or (pred_img is None):
            c3.image(np.ones((H,W,3),dtype=np.uint8)*200, caption="Error (N/A)")
        else:
            err = np.abs(pred_img.astype(np.float32) - gt_img.astype(np.float32)).mean(axis=2)
            norm = (err - err.min()) / (err.max() - err.min() + 1e-9)
            cmap = (plt_colormap(norm) if 'plt_colormap' in globals() else (np.stack([norm*255, np.zeros_like(norm), (1-norm)*255], axis=2))).astype(np.uint8)
            c3.image(cmap, caption="Error heatmap (normalized)")

    # Allow saving scores
    if st.button("Save scores to scores_ped2.npy"):
        np.save("scores_ped2.npy", scores)
        st.success("Saved scores_ped2.npy")

    st.success("Evaluation done.")


# small helper: fallback heatmap generator (if matplotlib not used)
def plt_colormap(arr_norm):
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    cmap = cm.get_cmap('jet')
    rgba = cmap(arr_norm)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb
