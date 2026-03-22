from ultralytics import YOLO
import cv2
import numpy as np


from pathlib import Path

def predict_folder(model_path, input_folder, output_folder="predictions", make_video=False, fps=30, save_masks=False):
    """
    Runs YOLO predictions on all images in a folder and optionally creates a video.
    """

    # Load YOLO model
    model = YOLO(model_path)

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    mask_folder = output_folder / "masks"
    if save_masks:
        mask_folder.mkdir(exist_ok=True)
    seginfo_folder = output_folder / "segmentation"
    if save_masks:
        seginfo_folder.mkdir(exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(p for p in input_folder.iterdir() if p.suffix.lower() in exts)

    video_writer = None

    for i, img_path in enumerate(image_paths):
        results = model.predict(source=str(img_path), conf=0.6, save=False, verbose=False)
        r = results[0]

        # ---------- Annotated image ----------
        annotated = r.plot()
        cv2.imwrite(str(output_folder / f"{img_path.stem}_pred.jpg"), annotated)

        # ---------- MASK GENERATION ----------
        if save_masks:
            h, w = r.orig_shape
            combined_mask = np.zeros((h, w), dtype=np.uint8)

            if r.masks is not None:
                masks = r.masks.data.cpu().numpy()          # [N, H, W]
                classes = r.boxes.cls.cpu().numpy().astype(int)

                for m, cls in zip(masks, classes):
                    label = model.names[cls]

                    # Exclude stationary! 
                    if label == "stove-area":
                        continue

                    combined_mask[m > 0.5] = 255

            cv2.imwrite(
                str(mask_folder / f"{img_path.stem}_mask.png"),
                combined_mask
            )
        # ---------- SEGMENTATION INFO (for GUI) ----------
        if save_masks and r.masks is not None:

            masks = r.masks.data.cpu().numpy() > 0.5   # bool [N,H,W]
            classes = r.boxes.cls.cpu().numpy().astype(int)
            boxes = r.boxes.xyxy.cpu().numpy()         # [N,4]

            keep_masks = []
            keep_classes = []
            keep_boxes = []
            keep_labels = []

            for m, cls, box in zip(masks, classes, boxes):
                label = model.names[cls]

                if label == "stove-area":
                    continue

                keep_masks.append(m.astype(np.uint8))
                keep_classes.append(cls)
                keep_boxes.append(box)
                keep_labels.append(label)

            if len(keep_masks) > 0:
                np.savez_compressed(
                    seginfo_folder / f"{img_path.stem}.npz",
                    masks=np.stack(keep_masks),
                    classes=np.array(keep_classes),
                    boxes=np.array(keep_boxes),
                    labels=np.array(keep_labels, dtype=object)
                )

        # ---------- Video ----------
        if make_video:
            if video_writer is None:
                h, w, _ = annotated.shape
                video_writer = cv2.VideoWriter(
                    str(output_folder / "prediction_video.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h)
                )
            video_writer.write(annotated)

        print(f"[{i+1}/{len(image_paths)}] {img_path.name}")

    if video_writer:
        video_writer.release()

    print("✔ Done!")


ROOT = Path(__file__).resolve().parents[1]
## TODO: Put this into config
MODEL_PATH = ROOT / "model/ultralytics-yolo-trained/weights/last.pt"
INPUT_FOLDER = ROOT / "data/raw/final-recording-dataset-run2-2/rgb"
OUTPUT_FOLDER = ROOT / "data/results/yolo-inference-result"

predict_folder(
    model_path=MODEL_PATH,
    input_folder=INPUT_FOLDER,
    output_folder=OUTPUT_FOLDER,
    make_video=True,
    fps=20,
    save_masks=True
)

