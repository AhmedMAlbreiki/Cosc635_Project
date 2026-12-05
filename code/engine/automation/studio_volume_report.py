"""Physical-scale defect voxel figures; saved-array reporting, no inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def exposed_faces(mask, dimensions, check=lambda: None):
    mask = np.asarray(mask)
    dimensions = np.asarray(dimensions, dtype=float)
    if mask.dtype != np.bool_ or mask.ndim != 3 or not 0 < mask.size <= 50000:
        raise ValueError('Expected bounded boolean defect mask [Z,Y,X]')
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        raise ValueError('Positive finite specimen dimensions [X,Y,Z] required')
    spacing = dimensions / np.array(mask.shape[::-1])
    faces = []
    # Each face uses XYZ corner offsets; mask neighbour axes are ZYX.
    offsets = {
        0: [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
            [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)]],
        1: [[(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)],
            [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)]],
        2: [[(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)],
            [(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]],
    }
    for axis in range(3):
        for side in range(2):
            check()
            neighbour = np.zeros_like(mask)
            destination, source = [slice(None)]*3, [slice(None)]*3
            destination[axis] = slice(1, None) if side == 0 else slice(None, -1)
            source[axis] = slice(None, -1) if side == 0 else slice(1, None)
            neighbour[tuple(destination)] = mask[tuple(source)]
            origins = np.argwhere(mask & ~neighbour)[:, ::-1]
            faces.append((origins[:, None, :]+np.array(offsets[axis][side]))*spacing)
    return np.concatenate(faces)


def comparison_figure(probability, truth, dimensions, threshold=.5, check=lambda: None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    probability = np.asarray(probability)
    if (probability.ndim != 3 or not 0 < probability.size <= 50000 or
            not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any()):
        raise ValueError('Finite bounded probability volume [Z,Y,X] in0..1 required')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in0..1')
    predicted = probability >= threshold
    if truth is not None:
        truth = np.asarray(truth)
        if truth.dtype != np.bool_ or truth.shape != predicted.shape:
            raise ValueError('Truth must be boolean and match the prediction grid')
    exposed_faces(np.zeros_like(predicted), dimensions, check)
    dimensions = np.asarray(dimensions, dtype=float)
    colors = {'truth': '#2878b5', 'prediction': '#15877b', 'TP': '#15877b',
              'FP': '#c63e82', 'FN': '#e39128'}
    panels = [('Predicted defect', [(predicted, colors['prediction'])])]
    metrics = dict(predicted_voxels=int(predicted.sum()), threshold=float(threshold))
    if truth is not None:
        tp, fp, fn = predicted & truth, predicted & ~truth, truth & ~predicted
        union = int((predicted | truth).sum())
        metrics.update(truth_voxels=int(truth.sum()), true_positive_voxels=int(tp.sum()),
                       false_positive_voxels=int(fp.sum()), false_negative_voxels=int(fn.sum()),
                       voxel_iou=float(tp.sum()/union) if union else 1.)
        panels = [('Ground-truth defect', [(truth, colors['truth'])]), panels[0],
                  ('Voxel agreement / errors', [(tp, colors['TP']), (fp, colors['FP']), (fn, colors['FN'])])]
    fig = plt.figure(figsize=(14, 5.5))
    fig.subplots_adjust(left=.02, right=.93, bottom=.16, top=.82, wspace=.25)
    try:
        for ordinal, (title, groups) in enumerate(panels):
            check()
            axis = fig.add_subplot(1, len(panels), ordinal+1, projection='3d')
            for mask, color in groups:
                faces = exposed_faces(mask, dimensions, check)
                if len(faces):
                    axis.add_collection3d(Poly3DCollection(faces, facecolor=color,
                        edgecolor='none', rasterized=True))
            corners = np.array([(x, y, z) for x in (0, dimensions[0])
                                for y in (0, dimensions[1]) for z in (0, dimensions[2])])
            for i, a in enumerate(corners):
                for b in corners[i+1:]:
                    if np.count_nonzero(a != b) == 1:
                        axis.plot(*np.stack((a, b)).T, color='#8c9298', linewidth=.65)
            axis.set(xlim=(0, dimensions[0]), ylim=(0, dimensions[1]), zlim=(0, dimensions[2]),
                     xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z depth (mm)', title=title)
            axis.set_box_aspect(tuple(dimensions))
            axis.set_proj_type('ortho')
            axis.view_init(elev=25, azim=-55)
            axis.tick_params(labelsize=8)
            axis.set_zticks((0, dimensions[2]/2, dimensions[2]))
            axis.set_zlabel('Z (mm)', labelpad=0, fontsize=9)
            if not any(mask.any() for mask, _ in groups):
                axis.text2D(.3, .5, 'No defect voxels', transform=axis.transAxes)
        subtitle = ('3D IoU: '+format(metrics['voxel_iou'], '.2%') if truth is not None
                    else 'Ground truth unavailable; prediction only')
        fig.suptitle('3D defect comparison | '+subtitle+' | threshold '+str(threshold)+'\n'
                     'Missing-material voxels; nominal specimen wireframe; identical physical scale; first specimen', fontsize=12)
        if truth is not None:
            fig.legend(handles=[Patch(color=colors[k], label=label) for k, label in
                       [('TP', 'Correct defect'), ('FP', 'False positive'), ('FN', 'Missed defect')]],
                       loc='lower center', ncol=3, frameon=False)
        return fig, metrics
    except Exception:
        plt.close(fig)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Existing Studio prediction.npz')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    parser.add_argument('--threshold', type=float, default=.5)
    args = parser.parse_args()
    from automation.studio_training_core import load_arrays
    if args.input.stat().st_size > 128*1024**2:
        raise ValueError('Saved NPZ exceeds128MiB')
    input_bytes = args.input.stat().st_size
    with args.input.open('rb') as stream:
        before = hashlib.file_digest(stream, 'sha256').hexdigest()
    arrays = load_arrays(args.input, dict(size_bytes=input_bytes, sha256=before))
    if 'output_target' in arrays and str(arrays['output_target'].item()) == 'footprint':
        raise ValueError('Footprint output has no physical depth; use its saved 2D report')
    probability = arrays['probability']
    truth = arrays.get('ground_truth')
    if probability.ndim != 4 or not len(probability) or (truth is not None and truth.shape != probability.shape):
        raise ValueError('Expected saved batched prediction/truth [B,Z,Y,X]')
    fig, metrics = comparison_figure(probability[0], truth[0] if truth is not None else None,
                                     arrays['specimen_dimensions_mm'], args.threshold)
    import matplotlib.pyplot as plt
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        fig.savefig(args.output/'comparison_3d.pdf', bbox_inches='tight')
        fig.savefig(args.output/'comparison_3d.png', dpi=160, bbox_inches='tight')
        with args.input.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != before:
                raise RuntimeError('Saved input changed during reporting')
        receipt = dict(input=str(args.input), input_sha256=before, metrics=metrics,
                       report_only=True, model_inference_executed=False)
        receipt['outputs'] = []
        for name in ('comparison_3d.pdf', 'comparison_3d.png'):
            path = args.output/name
            with path.open('rb') as stream:
                receipt['outputs'].append(dict(path=name, bytes=path.stat().st_size,
                    sha256=hashlib.file_digest(stream, 'sha256').hexdigest()))
        (args.output/'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        print(json.dumps(receipt))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    main()
