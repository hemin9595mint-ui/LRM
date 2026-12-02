import argparse
from pathlib import Path
from inference.predict import predict


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Enhance independent images or video frames using a released generator.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/scratch/generator.pt")
    parser.add_argument("--mode", choices=("single", "sequence"), default="single")
    parser.add_argument("--input", type=Path, required=True, help="An image file or a directory of images")
    parser.add_argument("--output", type=Path, required=True, help="A new or empty output directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--tile", type=int, default=256, help="Output tile edge, or 0 for full-frame inference")
    parser.add_argument("--halo", type=int, default=64, help="Context around each tile in pixels")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    if min(args.tile, args.halo) < 0:
        parser.error("--tile and --halo must be nonnegative")
    predict(args)


if __name__ == "__main__":
    main()
