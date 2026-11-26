import cv2
from ultralytics import YOLO
from blur_utils import apply_gaussian_blur, apply_pixelation


def run_privacy_filter(source=0, output_path: str | None = None):
    model = YOLO("yolo26n.pt")
    target_classes = {0, 67}
    use_pixelation = False

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    writer = None
    if output_path:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        results = model(frame, conf=0.45, verbose=False)

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id in target_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    if use_pixelation:
                        frame[y1:y2, x1:x2] = apply_pixelation(roi, blocks=12)
                    else:
                        frame[y1:y2, x1:x2] = apply_gaussian_blur(roi, kernel_size=61)

        mode_label = "Mode: Pixelation (Press M)" if use_pixelation else "Mode: Gaussian Blur (Press M)"
        cv2.putText(frame, mode_label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow("Auto-Blur Privacy Filter", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            use_pixelation = not use_pixelation

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_privacy_filter(source=0)