"""End-to-end SIITA sender and receiver network."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CATBlock, KeyedFeatureFusion, PostNet, ResBlock
from .config import ModelConfig
from .crypto import (
    build_context,
    cyclic_add,
    cyclic_remove,
    derive_keys,
    pack_measurements,
    unpack_measurements,
)
from .sensing import AdaptiveSensing, RecNet, SmartPreprocessor


class FeatureEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, channels, 5, padding=2),
            nn.GELU(),
            ResBlock(channels),
            nn.Conv2d(channels, channels, 4, stride=2, padding=1),
            nn.GELU(),
            CATBlock(channels),
            nn.Conv2d(channels, channels, 4, stride=2, padding=1),
            nn.GELU(),
            CATBlock(channels),
        )

    def forward(self, image):
        return self.body(image)


class FeatureDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            CATBlock(channels),
            nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1),
            nn.GELU(),
            CATBlock(channels),
            nn.ConvTranspose2d(channels, 32, 4, stride=2, padding=1),
            nn.GELU(),
            ResBlock(32),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, feature):
        return self.body(feature).clamp(-1, 1)


class SIITASystem(nn.Module):
    """
    Intelligent adaptive secure medical image encryption prototype.

    The packet contains encrypted CS measurements and an encrypted feature map.
    Counts, ratio map, context, and protected alpha belong in an authenticated
    sidecar (see crypto.seal_metadata).
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.preprocessor = SmartPreprocessor(
            c.block_size, c.feature_channels, c.attention_heads,
            c.transformer_depth, c.normalize_importance,
        )
        self.sensing = AdaptiveSensing(c.block_size, c.min_ratio, c.max_ratio)
        self.encoder = FeatureEncoder(c.feature_channels)
        self.fusion = KeyedFeatureFusion(c.feature_channels)
        self.decoder = FeatureDecoder(c.feature_channels)
        self.recnet = RecNet(self.sensing, c.reconstruction_phases)
        self.postnet = PostNet()

    def key_shapes(self, batch_size):
        blocks = (self.config.image_size // self.config.block_size) ** 2
        n = self.config.block_size ** 2
        feature_side = self.config.image_size // 4
        measurement_shape = (blocks, n)
        feature_shape = (
            self.config.feature_channels, feature_side, feature_side
        )
        return measurement_shape, feature_shape

    def build_keys(self, plain, user_keys, contexts=None):
        contexts = contexts or [build_context(image) for image in plain]
        measurement_shape, feature_shape = self.key_shapes(plain.shape[0])
        keys = derive_keys(
            contexts, user_keys, measurement_shape, feature_shape, plain.device
        )
        return contexts, keys

    def encrypt(self, plain, keys, target_ratio):
        saliency, importance = self.preprocessor(plain)
        measurements, counts, ratio_map, initial = self.sensing(
            plain, importance, target_ratio
        )
        feature = self.encoder(initial)
        fused, protected_alpha = self.fusion.encrypt(feature, keys[1])
        packet = {
            "measurement_cipher": cyclic_add(pack_measurements(measurements), keys[0]),
            "feature_cipher": cyclic_add(torch.tanh(fused), keys[2]),
        }
        private = {
            "counts": counts,
            "ratio_map": ratio_map,
            "protected_alpha": protected_alpha,
        }
        diagnostics = {
            "saliency": saliency,
            "importance": importance,
            "initial_reconstruction": initial,
        }
        return packet, private, diagnostics

    def decrypt(self, packet, keys, private):
        measurements = unpack_measurements(
            cyclic_remove(packet["measurement_cipher"], keys[0])
        )
        fused = torch.atanh(
            cyclic_remove(packet["feature_cipher"], keys[2]).clamp(-0.999999, 0.999999)
        )
        feature = self.fusion.decrypt(
            fused, keys[1], private["protected_alpha"]
        )
        guidance = self.decoder(feature)
        preliminary = self.recnet(
            measurements,
            private["counts"],
            private["ratio_map"],
            (self.config.image_size, self.config.image_size),
        )
        preliminary = (preliminary + 0.20 * guidance).clamp(-1, 1)
        return self.postnet(preliminary), preliminary, guidance

    def reconstruct(self, measurements, counts, ratio_map):
        """v2 receiver: the feature branch is computed locally from the decrypted
        measurements (no transmitted Cf / protected alpha); ratio_map is the
        realized counts/n returned by packet_v2.open_packet."""
        size = (self.config.image_size, self.config.image_size)
        guidance = self.decoder(self.encoder(self.sensing.backproject(measurements, counts, size)))
        preliminary = self.recnet(measurements, counts, ratio_map, size)
        preliminary = (preliminary + 0.20 * guidance).clamp(-1, 1)
        return self.postnet(preliminary), preliminary, guidance

    def forward(self, plain, user_keys, target_ratio=0.25):
        contexts, keys = self.build_keys(plain, user_keys)
        packet, private, diagnostics = self.encrypt(plain, keys, target_ratio)
        reconstruction, preliminary, guidance = self.decrypt(packet, keys, private)
        return {
            **packet,
            **private,
            **diagnostics,
            "contexts": contexts,
            "preliminary": preliminary,
            "guidance": guidance,
            "reconstruction": reconstruction,
        }
