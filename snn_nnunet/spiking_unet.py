"""BraTS 2D nnU-Net with independently configurable recurrent activations."""
from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.architectures.unet import PlainConvUNet

from snn_nnunet.paper_config import plif_options
from snn_nnunet.paper_unet import _plif, _reset_neurons
from snn_nnunet.precision import FP32Module, fp32_forward
from snn_nnunet.recurrent_config import CASCADE_MODEL, recurrent_options
from snn_nnunet.recurrent_neuron import make_selective_neuron
from snn_nnunet.surrogate import ATan


WIDTHS = (32, 64, 128, 256, 512, 512)
ENCODER = tuple(f'E{i}' for i in range(1, 7))
DECODER = tuple(f'D{i}' for i in range(1, 6))


def spiking_unet_options(values):
    if not isinstance(values, Mapping):
        raise ValueError('spiking_unet must be a mapping')
    fields = {'encoder_spiking', 'decoder_spiking', 'cmmlif_stages', 'plif', 'cmmlif',
              'deep_supervision', 'convlstm', 'architecture_version'}
    if values.keys() - fields:
        raise ValueError(f'Unknown spiking_unet options: {values.keys() - fields}')
    version = values.get('architecture_version', 2)
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported spiking_unet architecture_version')
    result = {'architecture_version': version}
    active = []
    for key, names in [('encoder_spiking', ENCODER), ('decoder_spiking', DECODER)]:
        enabled = values.get(key, True)
        if type(enabled) is not bool:
            raise ValueError(f'{key} must be boolean')
        result[key] = enabled
        if enabled:
            active.extend(names)
    stages = values.get('cmmlif_stages', [])
    if (not isinstance(stages, list) or any(s not in active for s in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError(f'cmmlif_stages must contain unique stages in enabled sections: {active}')
    result['cmmlif_stages'] = [stage for stage in active if stage in stages]
    convlstm = values.get('convlstm', {})
    if not isinstance(convlstm, Mapping) or convlstm.keys() - {'enabled'}:
        raise ValueError('convlstm accepts only enabled')
    enabled = convlstm.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('convlstm.enabled must be boolean')
    result['convlstm'] = {'enabled': enabled}
    result['plif'] = plif_options(values.get('plif', {}))
    cmmlif = values.get('cmmlif', {})
    if not isinstance(cmmlif, Mapping) or cmmlif.get('model', CASCADE_MODEL) != CASCADE_MODEL:
        raise ValueError('cmmlif must configure a cascaded_multitimescale_lif neuron')
    result['cmmlif'] = recurrent_options(dict(cmmlif, model=CASCADE_MODEL))
    ds = values.get('deep_supervision', {})
    if not isinstance(ds, Mapping) or ds.keys() - {'enabled', 'weights'}:
        raise ValueError('deep_supervision accepts enabled and weights')
    enabled = ds.get('enabled', True)
    weights = ds.get('weights', [1., .5, .25, .125, 0.])
    if (type(enabled) is not bool or not isinstance(weights, list) or len(weights) != 5
            or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights)
            or weights[0] <= 0 or not math.isfinite(sum(weights))):
        raise ValueError('Expected boolean deep supervision and five nonnegative weights with positive main weight')
    result['deep_supervision'] = {'enabled': enabled, 'weights': list(weights)}
    return result


class ConvLSTMCell2d(nn.Module):
    """One causal update on the current slice, with spatially aligned H and C."""
    def __init__(self, channels):
        super().__init__()
        self.gates = nn.Conv2d(2 * channels, 4 * channels, kernel_size=3, padding=1)

    def forward(self, features, state=None):
        if state is None:
            hidden = torch.zeros_like(features)
            memory = torch.zeros_like(features)
        else:
            hidden, memory = state
        i, f, g, o = self.gates(torch.cat((features, hidden), dim=1)).chunk(4, dim=1)
        memory = f.sigmoid() * memory + i.sigmoid() * g.tanh()
        return o.sigmoid() * memory.tanh(), memory


class SliceActivation(nn.Module):
    """Expose the current anatomical step to a native nnU-Net conv block."""
    def __init__(self, neuron):
        super().__init__()
        self.neuron = neuron
        self.step = 0

    def forward(self, current):
        return self.neuron(current, self.step)[0]


class SpikingUNet(FP32Module):
    def __init__(self, out_channels=3, **options):
        super().__init__()
        config = spiking_unet_options(options)
        self.deep_supervision_enabled = config['deep_supervision']['enabled']
        self.network = PlainConvUNet(
            input_channels=4, n_stages=6, features_per_stage=WIDTHS, conv_op=nn.Conv2d,
            kernel_sizes=[3] * 6, strides=[1, 2, 2, 2, 2, 2], n_conv_per_stage=2,
            num_classes=out_channels, n_conv_per_stage_decoder=2, conv_bias=True,
            norm_op=nn.InstanceNorm2d, norm_op_kwargs={'eps': 1e-5, 'affine': True},
            nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True},
            deep_supervision=self.deep_supervision_enabled)
        self.network.apply(self.network.initialize)
        self.convlstm = (ConvLSTMCell2d(self.network.encoder.output_channels[-1])
                         if config['convlstm']['enabled'] else None)
        self.lstm_state = None
        decoder = self.network.decoder
        if not self.deep_supervision_enabled:
            decoder.seg_layers = nn.ModuleList([decoder.seg_layers[-1]])
        # Stage containers register the activations. Keep a plain list for time updates.
        self.slice_activations = []
        stages = []
        if config['encoder_spiking']:
            stages.extend(zip(ENCODER, (s[-1] for s in self.network.encoder.stages)))
        if config['decoder_spiking']:
            if config['architecture_version'] >= 2:
                for i, upsample in enumerate(decoder.transpconvs):
                    activation = SliceActivation(_plif(config['plif'], channels=upsample.out_channels))
                    norm = nn.InstanceNorm2d(upsample.out_channels, affine=True)
                    decoder.transpconvs[i] = nn.Sequential(upsample, norm, activation)
                    self.slice_activations.append(activation)
            stages.extend(zip(DECODER, decoder.stages))
        for name, stage in stages:
            for index, block in enumerate(stage.convs):
                plif = config['plif']
                if index == 1 and name in config['cmmlif_stages']:
                    cell = make_selective_neuron(
                        block.conv.out_channels, config['cmmlif'], init_tau=plif['init_tau'],
                        w_per_channel=plif['w_per_channel'],
                        surrogate_function=ATan(alpha=plif['surrogate_alpha']), detach_reset=plif['detach_reset'])
                else:
                    cell = _plif(plif, channels=block.conv.out_channels)
                activation = SliceActivation(cell)
                block.nonlin = block.all_modules[-1] = activation
                self.slice_activations.append(activation)
        self.next_step = None

    def reset_states(self):
        self.next_step = None
        self.lstm_state = None
        _reset_neurons(self, preserve_diagnostics=True)

    @fp32_forward
    def forward(self, x, t0=0, *, return_auxiliary=False):
        if x.ndim != 5 or x.shape[2] != 4 or x.shape[1] == 0:
            raise ValueError('Expected nonempty [B,T,4,H,W] sequence')
        if return_auxiliary and not self.deep_supervision_enabled:
            raise ValueError('Auxiliary outputs require deep_supervision.enabled')
        if t0 == 0:
            self.reset_states()
        elif t0 != self.next_step:
            raise ValueError(f'Expected continuation at {self.next_step}, got {t0}')
        self.network.decoder.deep_supervision = return_auxiliary
        h, w = x.shape[-2:]
        # Keep at least two spatial samples for InstanceNorm at the bottleneck.
        ph, pw = (-h) % 32, (-w) % 32
        if h + ph == 32 and w + pw == 32:
            ph += 32
        outputs = [[] for _ in range(5 if return_auxiliary else 1)]
        for offset, frame in enumerate(x.unbind(1)):
            for activation in self.slice_activations:
                activation.step = t0 + offset
            frame = F.pad(frame, (0, pw, 0, ph))
            if self.convlstm is None:
                predictions = self.network(frame)
            else:
                skips = self.network.encoder(frame)
                self.lstm_state = self.convlstm(skips[-1], self.lstm_state)
                skips[-1] = self.lstm_state[0]
                predictions = self.network.decoder(skips)
            for scale, logits in enumerate(predictions if return_auxiliary else [predictions]):
                outputs[scale].append(logits if scale else logits[..., :h, :w])
        self.next_step = t0 + x.shape[1]
        volumes = tuple(torch.stack(slices, dim=2) for slices in outputs)
        return volumes if return_auxiliary else volumes[0]

    def detach_states(self):
        if self.lstm_state is not None:
            self.lstm_state = tuple(tensor.detach() for tensor in self.lstm_state)
        for activation in self.slice_activations:
            activation.neuron.detach()
