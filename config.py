from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 256
    block_size: int = 16
    feature_channels: int = 64
    attention_heads: int = 4
    transformer_depth: int = 2
    reconstruction_phases: int = 4
    min_ratio: float = 0.10
    max_ratio: float = 0.75
    # Eq. (3) fix (R1.8): normalize the saliency and transformer branches to mean 1 before
    # combining them. Off for the existing checkpoint; turn on only for a retrained model.
    normalize_importance: bool = False

    def __post_init__(self):
        if self.image_size % self.block_size:
            raise ValueError("image_size must be divisible by block_size")
        if self.feature_channels % self.attention_heads:
            raise ValueError("feature_channels must be divisible by attention_heads")
        if not 0 < self.min_ratio <= self.max_ratio <= 1:
            raise ValueError("Expected 0 < min_ratio <= max_ratio <= 1")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)
