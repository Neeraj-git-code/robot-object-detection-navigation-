"""
Bird's-Eye View (BEV) using planar homography (OpenCV).
Visualization only: NOT a calibrated metric map.
Run from project root:  python src\bird_eye_view.py
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "images", "val")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "bird_eye")

# ---------------------------------------------------------
# 1. SOURCE ROI (tuned for the 1280x720 frame shown in the report)
#    Side edges are lines from the vanishing point (VP) to two
#    road points, so they follow the road direction.
# ---------------------------------------------------------
VANISHING_POINT = (330, 325)
TOP_Y = 450            # far edge, below the car ahead
BOTTOM_Y = 590         # near edge, above the bonnet
BOTTOM_LEFT_X = 60
BOTTOM_RIGHT_X = 940

# ---------------------------------------------------------
# 2. ASSUMED CAMERA (only used to choose the BEV aspect ratio)
# ---------------------------------------------------------
CAM_HEIGHT_M = 1.3
FOCAL_PX = 1000.0
MAX_BEV_H = 1400

LABELS = ["TL", "TR", "BR", "BL"]


def build_source_points():
    vx, vy = VANISHING_POINT

    def x_at(y, x_bottom):
        k = (y - vy) / (BOTTOM_Y - vy)
        return vx + (x_bottom - vx) * k

    return np.float32([
        [x_at(TOP_Y, BOTTOM_LEFT_X), TOP_Y],
        [x_at(TOP_Y, BOTTOM_RIGHT_X), TOP_Y],
        [BOTTOM_RIGHT_X, BOTTOM_Y],
        [BOTTOM_LEFT_X, BOTTOM_Y],
    ])


def intersect(p1, p2, p3, p4):
    d = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
    if abs(d) < 1e-9:
        return None
    a = p1[0] * p2[1] - p1[1] * p2[0]
    b = p3[0] * p4[1] - p3[1] * p4[0]
    return ((a * (p3[0] - p4[0]) - (p1[0] - p2[0]) * b) / d,
            (a * (p3[1] - p4[1]) - (p1[1] - p2[1]) * b) / d)


def destination_size(src):
    """
    Output width = near-edge width in pixels (so the near road is NOT
    downsampled). Height follows from flat-road geometry:
    ground distance of image row  Z = f * h_cam / (y - y_horizon).
    """
    tl, tr, br, bl = src
    near_w = float(br[0] - bl[0])
    vp = intersect(tl, bl, tr, br)
    if vp is None or vp[1] >= tl[1] - 5:
        print("Warning: no valid vanishing point, using default aspect ratio.")
        return int(near_w), int(near_w * 0.8)
    vy = vp[1]
    z_near = FOCAL_PX * CAM_HEIGHT_M / (bl[1] - vy)
    z_far = FOCAL_PX * CAM_HEIGHT_M / (tl[1] - vy)
    width_m = near_w * z_near / FOCAL_PX
    depth_m = z_far - z_near
    px_per_m = near_w / width_m
    print(f"Vanishing point ~ ({vp[0]:.0f}, {vp[1]:.0f})")
    print(f"Assumed road patch ~ {width_m:.1f} m wide x {depth_m:.1f} m deep (approx.)")
    return int(near_w), int(min(depth_m * px_per_m, MAX_BEV_H))


def pick_points(image):
    win = "Click TL, TR, BR, BL (q to quit)"
    pts, canvas = [], image.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 4:
        cv2.imshow(win, canvas)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            sys.exit("Point picking cancelled.")
    cv2.destroyAllWindows()
    return np.float32(pts)


def validate_points(pts, w, h):
    if (pts[:, 0].min() < 0 or pts[:, 0].max() >= w
            or pts[:, 1].min() < 0 or pts[:, 1].max() >= h):
        raise ValueError("Source points lie outside the image.")
    tl, tr, br, bl = pts
    if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        raise ValueError("Points must be ordered TL, TR, BR, BL.")


def put_label(img, text, org, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_roi(image, pts):
    vis = image.copy()
    overlay = vis.copy()
    poly = pts.astype(np.int32)
    cv2.fillPoly(overlay, [poly], (0, 255, 0))
    vis = cv2.addWeighted(overlay, 0.2, vis, 0.8, 0)
    cv2.polylines(vis, [poly], True, (0, 255, 0), 2, cv2.LINE_AA)
    for p, name in zip(pts, LABELS):
        x, y = int(p[0]), int(p[1])
        cv2.circle(vis, (x, y), 6, (0, 0, 255), -1)
        tx = min(max(x + 10, 5), vis.shape[1] - 170)
        put_label(vis, f"{name} ({x},{y})", (tx, max(y - 10, 20)))
    return vis


def sharpen(img):
    """Mild unsharp mask (display only; does not add real detail)."""
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


def make_comparison(original_vis, bev):
    h = original_vis.shape[0]
    scale = h / bev.shape[0]
    # shrink only (INTER_AREA keeps it sharp); never enlarge the BEV
    if scale < 1.0:
        bev_show = cv2.resize(bev, (int(bev.shape[1] * scale), h), interpolation=cv2.INTER_AREA)
    else:
        bev_show = bev
    panel = np.full((h, bev_show.shape[1] + 40, 3), 255, np.uint8)
    y0 = (h - bev_show.shape[0]) // 2
    panel[y0:y0 + bev_show.shape[0], 20:20 + bev_show.shape[1]] = bev_show
    body = cv2.hconcat([original_vis, panel])
    bar = np.full((50, body.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, "Original image with road ROI", (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(bar, "Bird's-eye view (approx.)", (original_vis.shape[1] + 20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return cv2.vconcat([bar, body])


def contact_sheet(files, n=24, cols=6):
    """Thumbnails of the first n val images, to choose a good frame."""
    tiles = []
    for i, f in enumerate(files[:n]):
        im = cv2.imread(f)
        if im is None:
            continue
        t = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
        put_label(t, f"index {i}", (8, 24), 0.7)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros((180, 320, 3), np.uint8))
    return cv2.vconcat([cv2.hconcat(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="path to input image")
    parser.add_argument("--index", type=int, default=0, help="index in sorted val images")
    parser.add_argument("--scan", action="store_true", help="save a contact sheet of val images")
    parser.add_argument("--pick", action="store_true", help="click the 4 ROI points manually")
    parser.add_argument("--sharpen", action="store_true", help="apply mild sharpening to BEV")
    parser.add_argument("--show", action="store_true", help="show result windows")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(VAL_DIR, "*.jpg")))
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.scan:
        if not files:
            sys.exit(f"No .jpg images found in {VAL_DIR}")
        path = os.path.join(OUT_DIR, "candidates.jpg")
        cv2.imwrite(path, contact_sheet(files))
        sys.exit(f"Saved {path}. Pick a straight-road frame, then use --index N")

    if args.image:
        image_path = args.image
    else:
        if not files:
            sys.exit(f"No .jpg images found in {VAL_DIR}")
        image_path = files[args.index]

    image = cv2.imread(image_path)
    if image is None:
        sys.exit(f"Could not load image: {image_path}")
    h, w = image.shape[:2]
    print(f"Image: {image_path}  ({w} x {h})")

    src = pick_points(image) if args.pick else build_source_points()
    validate_points(src, w, h)
    print("Source points (TL, TR, BR, BL):\n", src)

    bev_w, bev_h = destination_size(src)
    print(f"BEV output size: {bev_w} x {bev_h}")
    dst = np.float32([[0, 0], [bev_w - 1, 0], [bev_w - 1, bev_h - 1], [0, bev_h - 1]])

    H = cv2.getPerspectiveTransform(src, dst)
    print("\nHomography matrix:\n", H)

    bev = cv2.warpPerspective(image, H, (bev_w, bev_h), flags=cv2.INTER_LINEAR)
    if args.sharpen:
        bev = sharpen(bev)

    roi_vis = draw_roi(image, src)
    comparison = make_comparison(roi_vis, bev)

    cv2.imwrite(os.path.join(OUT_DIR, "original_with_roi.jpg"), roi_vis)
    cv2.imwrite(os.path.join(OUT_DIR, "bird_eye_view.jpg"), bev)
    cv2.imwrite(os.path.join(OUT_DIR, "comparison.jpg"), comparison)
    print("\nSaved to:", OUT_DIR)

    if args.show:
        cv2.imshow("Original + ROI", roi_vis)
        cv2.imshow("Bird's-Eye View", bev)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()