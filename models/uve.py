import torch

from models.generator import AquaPhysicsMamba
from models.physics import RetinexPrior


ARCHITECTURE = "lrm1_uve_v1"
MODEL_CONFIG = dict(width=32, blocks=4, state=16, backend="reference", bidirectional=True,
                    noise_scale=0.1, eps=0.001, sigma=3.0)


def load_checkpoint(path, state=None):
    if state is None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    records = [state]
    if isinstance(state, dict) and "best_generator" in state:
        records.append(state["best_generator"])
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid generator checkpoint: {path}")
        tag = record.get("architecture")
        if tag == ARCHITECTURE:
            continue
        if (not isinstance(tag, str) or not tag.startswith("lrm1_") or not tag.endswith("_public_v1")
                or record.get("model_config") != MODEL_CONFIG):
            raise ValueError(f"Incompatible generator checkpoint for {ARCHITECTURE}: {path}")
        record["architecture"] = ARCHITECTURE
    return state


class VideoEnhancer(AquaPhysicsMamba):
    def __init__(self, sigma=3.0, **config):
        super().__init__(**config)
        self.retinex = RetinexPrior(sigma=sigma, eps=self.eps)

    def forward(self, observed):
        output = super().forward(observed)
        return dict(enhanced=output["J"], coarse=output["J0"], illumination=output["A"],
                    transmission=output["T"], noise=output["N"], reconstructed=output["I_hat"],
                    illumination_prior=self.retinex(observed))

    def enhance(self, observed):
        return super().forward(observed)["J"]
