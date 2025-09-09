from PIL import Image
import csv
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-3):

        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, current_loss):
        if self.best_loss is None:
            self.best_loss = current_loss
        elif self.best_loss - current_loss > self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

def add_coordinate_channels(tensor):

    B, C, H, W = tensor.shape
    device = tensor.device

    x_coords = torch.linspace(-1, 1, W, device=device).repeat(H, 1)
    y_coords = torch.linspace(-1, 1, H, device=device).unsqueeze(1).repeat(1, W)

    x_channel = x_coords.unsqueeze(0).expand(B, -1, -1).unsqueeze(1)
    y_channel = y_coords.unsqueeze(0).expand(B, -1, -1).unsqueeze(1)

    return torch.cat([tensor, x_channel, y_channel], dim=1)


def load_grayscale_image(path):
    img = Image.open(path).convert('L')
    img_tensor = torch.tensor(np.array(img),
                              dtype=torch.float32) / 255.0
    return img_tensor.unsqueeze(0).unsqueeze(0)

def warp_image_with_displacement(reference_img, displacement):

    B, C, H, W = reference_img.shape

    y_coords = torch.linspace(-1, 1, H, device=reference_img.device)
    x_coords = torch.linspace(-1, 1, W, device=reference_img.device)
    y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')

    base_grid = torch.stack((x_grid, y_grid), dim=2)  # [H, W, 2]
    base_grid = base_grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, H, W, 2]

    norm_disp = torch.zeros_like(displacement)
    norm_disp[:, 0, :, :] = displacement[:, 0, :, :] * (2 / W)  # dx
    norm_disp[:, 1, :, :] = -displacement[:, 1, :, :] * (
        2 / H)
    flow = norm_disp.permute(0, 2, 3, 1)

    warped_grid = base_grid + flow

    # Sample from the reference image using the warped grid
    warped_img = F.grid_sample(reference_img, warped_grid, mode='bilinear',
                               padding_mode='border', align_corners=True)

    return warped_img


def visualize_displacement(model_or_tensor, reference, cmap='viridis', save_path='outputs/displacement.png',
                           contour=False, N=300, roi_mask=None):

    if isinstance(model_or_tensor, torch.Tensor):
        pred_disp = model_or_tensor
    else:
        model_or_tensor.eval()
        with torch.no_grad():
            input_tensor = add_coordinate_channels(reference)
            pred_disp = model_or_tensor(input_tensor)  # [1,2,H,W]

    if roi_mask is not None:
        pred_disp = pred_disp * roi_mask.repeat(1, 2, 1, 1)

    u = pred_disp[0, 0, :, :].detach().cpu().numpy()
    v = pred_disp[0, 1, :, :].detach().cpu().numpy()
    H, W = u.shape

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4), dpi=300, constrained_layout=True)

    norm_u = mcolors.Normalize(vmin=u.min(), vmax=u.max())
    norm_v = mcolors.Normalize(vmin=v.min(), vmax=v.max())

    if contour:
        x = np.linspace(-1, 1, W)
        y = np.linspace(-1, 1, H)
        X, Y = np.meshgrid(x, y)

        cf0 = ax0.contourf(X, Y, np.flip(u, axis=0), levels=N, cmap=cmap, norm=norm_u)
        fig.colorbar(cf0, ax=ax0)
        ax0.set_title("Displacement u (horizontal) - Contour")
        ax0.axis('off')

        cf1 = ax1.contourf(X, Y, np.flip(v, axis=0), levels=N, cmap=cmap, norm=norm_v)
        fig.colorbar(cf1, ax=ax1)
        ax1.set_title("Displacement v (vertical) - Contour")
        ax1.axis('off')

    else:
        im0 = ax0.imshow(u, cmap=cmap, interpolation='bilinear', norm=norm_u)
        fig.colorbar(im0, ax=ax0)
        ax0.set_title("Displacement u (horizontal)")
        ax0.axis('off')

        im1 = ax1.imshow(v, cmap=cmap, interpolation='bilinear', norm=norm_v)
        fig.colorbar(im1, ax=ax1)
        ax1.set_title("Displacement v (vertical)")
        ax1.axis('off')

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.show()


def save_displacement_to_csv(model_or_tensor, reference, filename="outputs/displacement.csv", roi_mask=None):

    if isinstance(model_or_tensor, torch.Tensor):
        pred_disp = model_or_tensor
    else:
        model_or_tensor.eval()
        with torch.no_grad():
            input_tensor = add_coordinate_channels(reference)
            pred_disp = model_or_tensor(input_tensor)

    if roi_mask is not None:
        pred_disp = pred_disp * roi_mask.repeat(1, 2, 1, 1)

    u = pred_disp[0, 0, :, :].cpu().numpy()
    v = pred_disp[0, 1, :, :].cpu().numpy()
    H, W = u.shape

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "u", "v"])
        for i in range(H):
            for j in range(W):
                writer.writerow([i, j, u[i, j], v[i, j]])

    print(f"Displacement saved to {filename}")
