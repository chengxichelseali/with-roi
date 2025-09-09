from models.cnn_model import DisplacementCNN
from utils import load_grayscale_image, save_displacement_to_csv, add_coordinate_channels
import torch
import os
import time
from PIL import Image
import numpy as np
import train
import matplotlib.pyplot as plt
import matplotlib

def load_roi_mask(mask_path, device):

    roi_img = Image.open(mask_path).convert("L")
    roi_np = np.array(roi_img, dtype=np.float32) / 255.0
    roi_mask = torch.tensor((roi_np > 0.5).astype(np.float32), device=device)
    roi_mask = roi_mask.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return roi_mask, roi_np

def visualize_uv_displacement(pred_disp, roi_mask_np, cmap='viridis'):

    pred_disp_np = pred_disp.cpu().numpy()[0]
    u_disp, v_disp = pred_disp_np[0], pred_disp_np[1]

    min_val = min(np.min(u_disp[roi_mask_np==1]), np.min(v_disp[roi_mask_np==1]))
    max_val = max(np.max(u_disp[roi_mask_np==1]), np.max(v_disp[roi_mask_np==1]))

    cmap_used = matplotlib.colormaps[cmap].copy()
    cmap_used.set_bad(color='white')

    fig, axes = plt.subplots(1, 2, figsize=(12,5))

    masked_u = np.where(roi_mask_np==1, u_disp, np.nan)  # 非 ROI 区域设为 NaN
    im0 = axes[0].imshow(masked_u, cmap=cmap_used, vmin=min_val, vmax=max_val)
    axes[0].set_title('U Displacement')
    axes[0].axis('off')
    fig.colorbar(im0, ax=axes[0])

    masked_v = np.where(roi_mask_np==1, v_disp, np.nan)
    im1 = axes[1].imshow(masked_v, cmap=cmap_used, vmin=min_val, vmax=max_val)
    axes[1].set_title('V Displacement')
    axes[1].axis('off')
    fig.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.show()

def predict_and_save(model, reference, roi_mask_tensor, roi_mask_np, save_prefix="outputs/Circle/0001"):
    model.eval()
    with torch.no_grad():
        input_tensor = add_coordinate_channels(reference)
        pred_disp = model(input_tensor)
        pred_disp_masked = pred_disp * roi_mask_tensor.repeat(1,2,1,1)

    save_displacement_to_csv(pred_disp_masked, reference, filename=f"{save_prefix}_disp.csv")

    visualize_uv_displacement(pred_disp_masked, roi_mask_np)

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DisplacementCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    reference = load_grayscale_image("data/ohtcfrp_00.tif").to(device)  # [1,1,H,W]
    deformed = load_grayscale_image("data/ohtcfrp_01.tif").to(device)   # [1,1,H,W]

    roi_mask_tensor, roi_mask_np = load_roi_mask(
        "D:/chengxi/Codes/CNN-BASED-DIC-main-JUN9/data/roi.tif", device
    )

    print("Training start.")
    start_time = time.time()

    train.train(model, reference, deformed, optimizer,
                warmup=True, num_epochs=10, roi_mask=roi_mask_tensor)

    train.train(model, reference, deformed, optimizer,
                warmup=False, num_epochs=6000000, threshold=0.00407, roi_mask=roi_mask_tensor)

    end_time = time.time()
    print("Training over.")

    total_training_time = end_time - start_time
    mins, secs = divmod(total_training_time, 60)
    print(f"\nTotal training time: {int(mins)} min {secs:.2f} sec")

    os.makedirs("D:/chengxi/Codes/CNN-BASED-DIC-main-JUN9/outputs/Circle", exist_ok=True)
    predict_and_save(model, reference, roi_mask_tensor, roi_mask_np,
                     save_prefix="D:/chengxi/Codes/CNN-BASED-DIC-main-JUN9/outputs/Circle/0001")
    print("Displacement prediction CSV saved and U/V displacement displayed.")
