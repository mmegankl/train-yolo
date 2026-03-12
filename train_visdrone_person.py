import argparse
from pathlib import Path
from ultralytics import YOLO

# Train YOLO11n on VisDrone using only classes 0 (pedestrian) and 1 (people),
# merged into a single class for simpler downstream integration.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--data", default="VisDrone.yaml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/visdrone")
    parser.add_argument("--name", default="yolo11n_person_cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.model).exists():
        raise FileNotFoundError(
            f"Base model '{args.model}' not found. Put yolo11n.pt in the repo root or pass --model."
        )

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        classes=[0, 1],
        single_cls=True,
        project=args.project,
        name=args.name,
        pretrained=True,
        cache=False,
    )


if __name__ == "__main__":
    main()
