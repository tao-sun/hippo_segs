"""FP32 sliding-window inference for the SNN nnU-Net integration."""

from contextlib import contextmanager
import importlib
from itertools import combinations, product
from threading import RLock

import torch
from tqdm import tqdm

from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
from nnunetv2.utilities.helpers import empty_cache
from snn_nnunet.precision import configure_full_precision, require_fp32, require_fp32_module


class FP32nnUNetPredictor(nnUNetPredictor):
    """Keep network execution, Gaussian weights, and tile accumulation in FP32."""

    @torch.inference_mode()
    def predict_sliding_window_return_logits(self, input_image):
        network = self.network
        if isinstance(network, torch.nn.parallel.DistributedDataParallel):
            network = network.module
        core = getattr(network, 'core', None)
        if getattr(core, 'convlstm', None) is None:
            return super().predict_sliding_window_return_logits(input_image)

        # A native 3D sliding window would restart H/C at every depth tile.
        # Scan each in-plane tile and each mirror view independently from z=0.
        network.to(self.device).eval()
        require_fp32(input_image, 'Inference input')
        axis = network.temporal_axis
        plane_axes = [a for a in range(3) if a != axis]
        tile_shape = tuple(self.configuration_manager.patch_size[a] for a in plane_axes)
        image, crop = pad_nd_image(input_image.cpu().movedim(1 + axis, 1),
                                   tile_shape, return_slicer=True)
        _, depth, height, width = image.shape
        steps = compute_steps_for_sliding_window((height, width), tile_shape, self.tile_step_size)
        logits = image.new_zeros((self.label_manager.num_segmentation_heads, depth, height, width))
        counts = image.new_zeros((height, width))
        weight = (compute_gaussian(tile_shape, sigma_scale=1/8, value_scaling_factor=10,
                                   dtype=torch.float32, device=torch.device('cpu'))
                  if self.use_gaussian else 1.)
        mirrors = (self.allowed_mirroring_axes or ()) if self.use_mirroring else ()
        # Dimensions in [B,C,Z,H,W] after moving the scan axis to Z.
        mirror_dims = [3 + plane_axes.index(a) for a in mirrors if a != axis]
        views = [dims for size in range(len(mirror_dims) + 1) for dims in combinations(mirror_dims, size)]
        try:
            for y, x in product(*steps):
                rows = slice(y, y + tile_shape[0])
                cols = slice(x, x + tile_shape[1])
                for dims in views:
                    for start in range(0, depth, network.k):
                        z = slice(start, min(start + network.k, depth))
                        tile = image[:, z, rows, cols].unsqueeze(0).to(self.device)
                        if dims:
                            tile = tile.flip(dims)
                        pred = network(tile.movedim(2, 2 + axis), t0=start).movedim(2 + axis, 2)
                        if dims:
                            pred = pred.flip(dims)
                        logits[:, z, rows, cols] += pred[0].cpu() * weight
                counts[rows, cols] += weight * len(views)
        finally:
            core.reset_states()
        logits.div_(counts)
        if not logits.isfinite().all():
            raise FloatingPointError('Non-finite ConvLSTM logits after tile accumulation')
        return logits[(slice(None), *crop[1:])].movedim(1, 1 + axis)

    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(
        self, data: torch.Tensor, slicers, do_on_device: bool = True
    ):
        results_device = self.device if do_on_device else torch.device("cpu")
        predicted_logits = n_predictions = prediction = gaussian = tile = None
        try:
            configure_full_precision()
            require_fp32(data, "Inference input")
            require_fp32_module(self.network)
            # The public nnU-Net predictor enables AMP outside this method.
            # Disable it here, inside that context, for the whole tile path.
            with torch.autocast(self.device.type, enabled=False):
                data = data.to(device=results_device, dtype=torch.float32)
                predicted_logits = torch.zeros(
                    (self.label_manager.num_segmentation_heads, *data.shape[1:]),
                    dtype=torch.float32, device=results_device,
                )
                n_predictions = torch.zeros(
                    data.shape[1:], dtype=torch.float32, device=results_device,
                )
                gaussian = (
                    compute_gaussian(
                        tuple(self.configuration_manager.patch_size),
                        sigma_scale=1. / 8, value_scaling_factor=10,
                        dtype=torch.float32, device=results_device,
                    )
                    if self.use_gaussian else 1.0
                )
                for sl in tqdm(slicers, disable=not self.allow_tqdm):
                    tile = data[sl].unsqueeze(0).contiguous().to(
                        device=self.device, dtype=torch.float32,
                    )
                    prediction = self._internal_maybe_mirror_and_predict(tile)[0].to(
                        device=results_device, dtype=torch.float32,
                    )
                    if not torch.isfinite(prediction).all():
                        raise FloatingPointError("Non-finite SNN logits during FP32 inference")
                    predicted_logits[sl] += prediction * gaussian
                    n_predictions[sl[1:]] += gaussian
                predicted_logits.div_(n_predictions)
                if not torch.isfinite(predicted_logits).all():
                    raise FloatingPointError("Non-finite logits after FP32 tile accumulation")
                return predicted_logits
        except Exception:
            # nnU-Net retries CPU accumulation while handling this exception.
            # Its traceback must not retain the failed attempt's GPU buffers.
            data = predicted_logits = n_predictions = prediction = gaussian = tile = None
            compute_gaussian.cache_clear()
            empty_cache(self.device)
            empty_cache(results_device)
            raise


_native_validation_lock = RLock()


@contextmanager
def native_fp32_predictor():
    """Use FP32 in the pinned native trainer's validation, then restore its factory.

    nnU-Net 2.8.1 constructs its predictor directly from a module global and
    provides no predictor factory argument to perform_actual_validation.
    """
    native_trainer = importlib.import_module(
        "nnunetv2.training.nnUNetTrainer.nnUNetTrainer"
    )
    with _native_validation_lock:
        original = native_trainer.nnUNetPredictor
        native_trainer.nnUNetPredictor = FP32nnUNetPredictor
        try:
            yield
        finally:
            native_trainer.nnUNetPredictor = original
