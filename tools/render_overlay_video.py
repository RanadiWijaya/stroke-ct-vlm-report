"""Render a scroll-through video of one CT volume: CT | ground truth | Step 7 detector prediction, slice by slice.

Run on the LAB PC from the repository root (needs the Step 7 weights and detector_config.json, see README):

    python tools/render_overlay_video.py --case MBHV_0a040036_44cc017f8a --tag hemorrhage_success
    python tools/render_overlay_video.py --case CPA_39068f9b1cae --tag ischemic_success --fps 6

Each frame has three 512 x 512 panels in the brain window (0 to 80 HU), display convention of the app (patient right on
the image left): "CT z=N", "Ground truth" (mask fill and outline, blue ischemic, red hemorrhage) and "Prediction" (YOLO26s
boxes with confidence). The prediction is computed live with stroke_vlm/detector_app.py (load_input, detect), so it uses
exactly the app's preprocessing and the frozen post-processing from outputs/step7/detector_config.json; nothing is tuned
here. Use held-out cases only (Step 6 test cases or absent probes), never training cases.

Writes <out>/<tag>_<case>.mp4 (H.264 via imageio-ffmpeg, full size) and <out>/<tag>_<case>.gif (half size).
Default output folder is C:/Ranadi/report_figures/videos, outside the repository: CT images never go into git.
Research prototype, not for clinical use.
"""
import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, 'stroke_vlm'))
import detector_app  # noqa: E402
from findings import load_mask_ras  # noqa: E402

CLASS_COLOURS = [(80, 160, 255), (255, 60, 60)]   # same as detector_app.draw_slice: ischemic blue, hemorrhage red
PANEL = 512
TITLE_HEIGHT = 34
FOOTER_HEIGHT = 62   # 34 + 512 + 62 = 608, divisible by 16 for H.264


def load_font(size):
    for name in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_ground_truth(label_path, ct_shape):
    mask_ras = load_mask_ras(label_path)['mask'].astype(np.uint8)
    # (x, y, z) RAS -> (z, row, col) display, identical to step7_detector_finetune.load_case_display
    mask_display = np.ascontiguousarray(np.transpose(mask_ras, (2, 1, 0))[:, ::-1, ::-1])
    if mask_display.shape != ct_shape:
        raise RuntimeError(f'Mask shape {mask_display.shape} does not match CT shape {ct_shape} after RAS reorientation.')
    return mask_display


def panel_ct(windowed_slice):
    return np.stack([windowed_slice] * 3, axis=-1).astype(np.float32)


def panel_ground_truth(windowed_slice, mask_slice):
    image = panel_ct(windowed_slice)
    for class_index, label_value in ((0, 1), (1, 2)):
        region = mask_slice == label_value
        if not region.any():
            continue
        colour = np.array(CLASS_COLOURS[class_index], dtype=np.float32)
        image[region] = 0.6 * image[region] + 0.4 * colour
        outline = region & ~ndimage.binary_erosion(region, iterations=2)
        image[outline] = colour
    return image


def panel_prediction(windowed_slice, slice_detections, font):
    image = Image.fromarray(np.stack([windowed_slice] * 3, axis=-1))
    panel_draw = ImageDraw.Draw(image)
    for row in slice_detections:
        colour = CLASS_COLOURS[row['class_index']]
        panel_draw.rectangle([row['x0'], row['y0'], row['x1'], row['y1']], outline=colour, width=2)
        label = f'{detector_app.CLASS_LABELS_EN[row["class_index"]]} {row["score"]:.2f}'
        text_x, text_y = row['x0'], max(0, row['y0'] - 18)
        panel_draw.rectangle(panel_draw.textbbox((text_x, text_y), label, font=font), fill=(0, 0, 0))
        panel_draw.text((text_x, text_y), label, fill=colour, font=font)
    return np.asarray(image, dtype=np.float32)


def render_frame(windowed, mask_display, detections, slice_index, case_id, config, fonts):
    width = 3 * PANEL
    canvas = Image.new('RGB', (width, TITLE_HEIGHT + PANEL + FOOTER_HEIGHT), (0, 0, 0))
    slice_detections = [row for row in detections if row['slice_index'] == slice_index]
    has_gt = bool(mask_display[slice_index].any())
    panels = [panel_ct(windowed[slice_index]),
              panel_ground_truth(windowed[slice_index], mask_display[slice_index]),
              panel_prediction(windowed[slice_index], slice_detections, fonts['small'])]
    titles = [f'CT z={slice_index} / {windowed.shape[0] - 1}',
              'Ground truth' + ('' if has_gt else ' (no lesion on this slice)'),
              f'Prediction YOLO26s ({len(slice_detections)} box{"es" if len(slice_detections) != 1 else ""})']
    draw = ImageDraw.Draw(canvas)
    for panel_index, (panel, title) in enumerate(zip(panels, titles)):
        canvas.paste(Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8)), (panel_index * PANEL, TITLE_HEIGHT))
        draw.text((panel_index * PANEL + 10, 7), title, fill=(255, 255, 255), font=fonts['title'])
        if panel_index:
            draw.line([(panel_index * PANEL, 0), (panel_index * PANEL, TITLE_HEIGHT + PANEL)], fill=(90, 90, 90), width=2)
    footer_y = TITLE_HEIGHT + PANEL + 6
    legend_x = 10
    for class_index, name in enumerate(detector_app.CLASS_LABELS_EN):
        draw.rectangle([legend_x, footer_y + 3, legend_x + 14, footer_y + 17], fill=CLASS_COLOURS[class_index])
        draw.text((legend_x + 20, footer_y + 1), name, fill=(255, 255, 255), font=fonts['small'])
        legend_x += 130
    thresholds = config['score_thresholds']
    draw.text((legend_x + 10, footer_y + 1),
              f'Case {case_id}. Prediction after the app post-processing: score >= {thresholds["ischemic"]:.2f} ischemic, '
              f'>= {thresholds["hemorrhage"]:.2f} hemorrhage, slice consistency {"on" if config.get("slice_consistency") else "off"}.',
              fill=(200, 200, 200), font=fonts['small'])
    draw.text((10, footer_y + 26), 'Research prototype, not for clinical use. Brain window 0 to 80 HU; patient right on the image left.',
              fill=(255, 200, 80), font=fonts['small'])
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--case', required=True, help='case id, for example MBHV_0a040036_44cc017f8a')
    parser.add_argument('--tag', required=True, help='file name prefix, for example hemorrhage_success')
    parser.add_argument('--images', default=os.path.join(REPO_ROOT, '..', 'data', 'images_all'))
    parser.add_argument('--labels', default=os.path.join(REPO_ROOT, '..', 'data', 'labels_all'))
    parser.add_argument('--config', default=os.path.join(REPO_ROOT, 'outputs', 'step7', 'detector_config.json'))
    parser.add_argument('--out', default=os.path.join(REPO_ROOT, '..', 'report_figures', 'videos'))
    parser.add_argument('--fps', type=float, default=5.0)
    args = parser.parse_args()

    detector, config = detector_app.load_detector(args.config)
    loaded = detector_app.load_input(os.path.join(args.images, f'{args.case}_0000.nii.gz'))
    detections = detector_app.detect(detector, config, loaded)
    mask_display = load_ground_truth(os.path.join(args.labels, f'{args.case}.nii.gz'), loaded['windowed'].shape)
    findings = detector_app.build_findings(detections, loaded)

    fonts = {'title': load_font(18), 'small': load_font(14)}
    frames = [render_frame(loaded['windowed'], mask_display, detections, slice_index, args.case, config, fonts)
              for slice_index in range(loaded['windowed'].shape[0])]

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(os.path.abspath(args.out), f'{args.tag}_{args.case}')
    with imageio.get_writer(stem + '.mp4', fps=args.fps, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=8) as writer:
        for frame in frames:
            writer.append_data(frame)
    gif_frames = [np.asarray(Image.fromarray(frame).resize((frame.shape[1] // 2, frame.shape[0] // 2), Image.LANCZOS)) for frame in frames]
    imageio.mimsave(stem + '.gif', gif_frames, duration=1000.0 / args.fps, loop=0)

    gt_slices = np.where(mask_display.reshape(mask_display.shape[0], -1).any(axis=1))[0]
    box_slices = sorted({row['slice_index'] for row in detections})
    print(f'case {args.case}: {len(frames)} slices, spacing {findings["spacing_mm"]}')
    print(f'  GT labels {np.unique(mask_display).tolist()}, GT slices {gt_slices.min() if len(gt_slices) else None} to '
          f'{gt_slices.max() if len(gt_slices) else None} ({len(gt_slices)})')
    print(f'  detections {len(detections)} on {len(box_slices)} slices; lesions {findings["lesions"]}')
    for extension in ('.mp4', '.gif'):
        print(f'  {stem + extension}: {os.path.getsize(stem + extension) / 1e6:.2f} MB, {len(frames) / args.fps:.1f} s at {args.fps:g} fps')


if __name__ == '__main__':
    main()
