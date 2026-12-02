import argparse
import json
import time

import torch

from models.uve import ARCHITECTURE, MODEL_CONFIG, VideoEnhancer
from models.generator import PatchDiscriminator


def main():
    parser = argparse.ArgumentParser(description="Measure parameter counts and optional synchronized RGB generation time.")
    parser.add_argument("--time", action="store_true", help="Time 100 five-frame clips after 20 warmup passes")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = VideoEnhancer(**MODEL_CONFIG).eval()
    result = dict(architecture=ARCHITECTURE, model_config=MODEL_CONFIG, torch=str(torch.__version__),
                  generator_parameters=sum(p.numel() for p in model.parameters()),
                  discriminator_parameters=sum(p.numel() for p in PatchDiscriminator().parameters()))
    if args.time:
        device = torch.device(args.device)
        model.to(device)
        clip = torch.rand(1, 5, 3, 256, 256, device=device)
        with torch.inference_mode():
            for _ in range(20):
                model.enhance(clip)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(100):
                model.enhance(clip)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
        result.update(device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                      seconds_per_frame=elapsed / 500, seconds_per_clip=elapsed / 100, warmups=20, clips=100)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
