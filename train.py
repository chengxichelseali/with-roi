from utils import add_coordinate_channels, warp_image_with_displacement, EarlyStopping
from loss import compute_main_loss, compute_warmup_loss

def train(model, reference, deformed, optimizer, num_epochs=100, warmup=False, threshold=None, roi_mask=None):
    early_stopper = EarlyStopping(min_delta=1e-6, patience=500)
    loss_log = []

    for epoch in range(num_epochs):
        epoch_losses = []

        for i in range(100):
            optimizer.zero_grad()

            input_tensor = add_coordinate_channels(reference)
            pred_disp = model(input_tensor)

            I_pred = warp_image_with_displacement(reference, pred_disp)

            if roi_mask is not None:
                I_pred = I_pred * roi_mask
                deformed_masked = deformed * roi_mask
            else:
                deformed_masked = deformed

            if warmup:
                image_loss = compute_warmup_loss(I_pred, deformed_masked)
            else:
                image_loss = compute_main_loss(I_pred, deformed_masked)

            loss = image_loss

            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        loss_log.append(avg_loss)
        print(f"Epoch {epoch}: Loss = {avg_loss:.6f}")

        if threshold is not None and avg_loss < threshold:
            print(f" Loss {avg_loss:.6f} < threshold {threshold}, training stopped early.")
            break

        early_stopper(avg_loss)
        if early_stopper.early_stop:
            if warmup:
                print("Early stopping triggered during warmup stage.")
            else:
                print("Early stopping triggered during main stage.")
            break

