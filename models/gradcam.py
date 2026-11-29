import cv2
import numpy as np
import torch


class GradCAM:
    """
    Computes Gradient-weighted Class Activation Maps (Grad-CAM) for a target
    convolutional layer to visualize which facial regions drive fake predictions.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register PyTorch hooks to intercept forward activations and backward gradients
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, original_rgb_image: np.ndarray) -> np.ndarray:
        """
        Args:
            input_tensor: Normalized tensor of shape (1, 3, 224, 224)
            original_rgb_image: Numpy RGB uint8 image of shape (224, 224, 3)
        Returns:
            overlay: RGB uint8 image with Grad-CAM heatmap blended on top
        """
        self.model.zero_grad()

        # 1. Forward pass
        output = self.model(input_tensor)
        score = output[:, 0].sum()

        # 2. Backward pass to populate self.gradients
        score.backward()

        # 3. Channel-wise Global Average Pooling of gradients -> shape (1, C, 1, 1)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # 4. Weighted combination of forward activation maps -> shape (7, 7)
        cam = torch.sum(weights * self.activations, dim=1).squeeze().cpu().numpy()

        # 5. Apply ReLU (keep only positive evidence for Fake) and normalize to [0, 1]
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (original_rgb_image.shape[1], original_rgb_image.shape[0]))
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # 6. Convert to JET colormap and blend with original face crop
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(original_rgb_image, 0.6, heatmap, 0.4, 0)
        return overlay