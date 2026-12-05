"""One bounded Studio job, launched by desktop or the standalone command below."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time


class Stopped(RuntimeError):
    pass


class Gate:
    frozen_sources = {
        'automation/volumetric_thermal.py': '52b60a14c9ec8f2f52de71cc73bf23b7fb8466e2ab2bac60c074d27e3c784b3d',
        'automation/volumetric_geometry.py': 'c3d42f1dff646a0ba7d53775198aebb9796f55ff7cabfa80d623a6de4c0f703f',
        'automation/volumetric_parallel_thermal.py': 'f369fcc99b67c0a8f2322e0fd303f4dbd02ef9ea941bb88f9caeb192fed4b9a4',
        'automation/volumetric_large_batch.py': 'ddf5415636b077797d40abc7db80a97624c93dadd3bacd95681dfc79d7667650',
    }
    def __init__(self, request, directory):
        self.directory = directory
        self.root = Path(__file__).resolve().parents[1]
        self.deadline = time.monotonic() + request['config']['training']['runtime_s']
        self.sources = request['source_sha256']
        self.last_resources = 0
        self.verify_sources()

    def verify_sources(self):
        for path, expected in {**self.sources, **self.frozen_sources}.items():
            target = (self.root/path).resolve()
            if not target.is_relative_to(self.root/'automation') or target.suffix != '.py':
                raise ValueError('Invalid source binding')
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Source changed since dispatch: '+path)

    def __call__(self):
        if (self.directory/'STOP').exists() or (self.root/'STOP').exists() or (self.root/'STOP.txt').exists():
            raise Stopped('Stop requested')
        if time.monotonic() >= self.deadline:
            raise Stopped('Run time limit reached')
        now = time.monotonic()
        if now-self.last_resources > 5:
            import psutil
            if psutil.virtual_memory().available < 2*1024**3 or shutil.disk_usage(self.directory).free < 10*1024**3:
                raise Stopped('Memory or disk reserve reached')
            self.last_resources = now


def progress(fraction, **metrics):
    print(json.dumps(dict(event='progress', progress=fraction, metrics=metrics), allow_nan=False), flush=True)


def train(experiment, directory, gate, resume_manifest=None):
    import numpy as np
    import torch
    from automation.studio_training_core import save_checkpoint
    c = experiment.config['training']
    optimizer_class = torch.optim.AdamW if c['optimizer'] == 'adamw' else torch.optim.Adam
    groups = [dict(params=experiment.decoder.parameters(), lr=c['learning_rate'])]
    adaptive = experiment.config['heating']['kind'] in ('policy_cnn', 'policy_recursive', 'policy_closed_loop')
    if experiment.config['heating']['kind'] == 'policy_closed_loop':
        adaptive = experiment.config['heating']['closed_loop_strategy'] == 'learned'
    if adaptive:
        groups.append(dict(params=experiment.policy.parameters(), lr=c['policy_learning_rate']))
    optimizer = optimizer_class(groups, weight_decay=c['weight_decay'])
    order_rng = np.random.default_rng(c['seed'])
    micro = min(c['batch_size'], 8 if experiment.device.type == 'cpu' else 32)
    if experiment.config['simulator']['size_mode'] == 'dimension_aware':
        micro = min(micro, 8)
    if experiment.config['reconstruction']['kind'] == 'recurrent_unet':
        micro = min(micro, c.get('physical_batch_size', 2))
    # CPU inherits64Mcellsteps; lower the physical microbatch without changing logical batch.
    cells = experiment.config['simulator']['nxy']**2 * experiment.config['simulator']['nz']
    micro = min(micro, max(1, (64_000_000 if experiment.device.type == 'cpu' else 512_000_000)//(cells*160)))
    total_steps = min(c['max_steps'], c['epochs'] * math.ceil(c['train_samples']/c['batch_size']))
    best, best_path, step, metrics = -1., None, 0, {}
    curve = []
    stopped = None
    patience = c.get('early_stopping_patience', 0)
    min_delta = c.get('early_stopping_min_delta', 0.)
    patience_best, stale_checks = None, 0
    early_stopped = False

    validation_groups = {}

    def validate():
        experiment.decoder.eval()
        experiment.policy.eval()
        values, losses = [], []
        with torch.no_grad():
            for start in range(0, c['validation_samples'], micro):
                gate()
                indices = list(range(start, min(start+micro, c['validation_samples'])))
                target = experiment.targets(indices, 'validation')
                seeds = [c['seed']+10000000+i*32 for i in indices]
                features, _ = experiment.observe(target, seeds, c['seed']+start+20000000)
                logits = experiment.predict(features)
                loss = experiment.loss(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite validation loss')
                losses.append((float(loss), len(indices)))
                probability = logits.sigmoid()[:, 0]
                values.extend(experiment.iou(probability, target).cpu().tolist())
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite validation IoU')
        families = experiment.config['defects']['families']
        validation_groups.clear()
        for family in families:
            selected_values = [v for i, v in enumerate(values) if families[i % len(families)] == family]
            if selected_values:
                validation_groups[family] = dict(iou=float(np.mean(selected_values)), count=len(selected_values))
        return float(np.mean(values)), sum(v*n for v, n in losses)/len(values)

    try:
        if resume_manifest is not None:
            gate()
            score, validation_loss = validate()
            gate.verify_sources()
            selected = directory/'checkpoint_000000'
            selected.mkdir()
            best_path = save_checkpoint(experiment, selected, 0, score)
            best = patience_best = score
            metrics = dict(step=0, validation_iou=score, validation_loss=validation_loss,
                           validation_by_family=dict(validation_groups))
            curve.append(metrics.copy())
            progress(0, **metrics)
        for epoch in range(c['epochs']):
            permutation = order_rng.permutation(c['train_samples']).tolist()
            for start in range(0, len(permutation), c['batch_size']):
                gate()
                experiment.decoder.train()
                experiment.policy.train()
                chosen = permutation[start:start+c['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                loss_value = 0.
                training_iou = 0.
                for offset in range(0, len(chosen), micro):
                    indices = chosen[offset:offset+micro]
                    split = f'train_epoch_{epoch}' if c.get('fresh_geometry_each_epoch', False) else 'train'
                    target = experiment.targets(indices, split)
                    seeds = [c['seed'] + (step*c['train_samples']+i)*32 for i in indices]
                    features, _ = experiment.observe(target, seeds, c['seed']+step*1000+offset)
                    logits = experiment.predict(features)
                    loss = experiment.loss(logits, target) * len(indices)/len(chosen)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite loss')
                    loss.backward()
                    loss_value += float(loss.detach())
                    with torch.no_grad():
                        training_iou += float(experiment.iou(logits.sigmoid()[:, 0], target).mean()) * len(indices)/len(chosen)
                gate()
                parameters = list(experiment.decoder.parameters()) + (list(experiment.policy.parameters()) if adaptive else [])
                norm = torch.nn.utils.clip_grad_norm_(parameters, c['gradient_clip'] or float('inf'), error_if_nonfinite=True)
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in parameters):
                    raise RuntimeError('Optimizer produced nonfinite weights')
                step += 1
                metrics = dict(step=step, epoch=epoch+1, loss=loss_value, gradient_norm=float(norm),
                               training_iou=training_iou,
                               physical_forwards=experiment.forwards, logical_batch=len(chosen), physical_batch=micro)
                if step % c['validation_every'] == 0 or step == total_steps:
                    score, validation_loss = validate()
                    metrics['validation_iou'] = score
                    metrics['validation_loss'] = validation_loss
                    metrics['validation_by_family'] = dict(validation_groups)
                    if score > best:
                        gate.verify_sources()
                        selected = directory/f'checkpoint_{step:06d}'
                        selected.mkdir()
                        best_path = save_checkpoint(experiment, selected, step, score)
                        best = score
                    if patience_best is None or score > patience_best + min_delta:
                        patience_best, stale_checks = score, 0
                    else:
                        stale_checks += 1
                    metrics['validation_checks_without_improvement'] = stale_checks
                    early_stopped = bool(patience and stale_checks >= patience)
                curve.append(metrics.copy())
                progress(step/total_steps, **metrics)
                if step >= total_steps or early_stopped:
                    break
            if step >= total_steps or early_stopped:
                break
    except Stopped as error:
        stopped = str(error)
    (directory/'learning_curve.json').write_text(json.dumps(curve, indent=2), encoding='utf-8')
    manifest_raw = Path(best_path).read_bytes() if best_path else None
    return dict(status='stopped' if stopped else 'completed', error=stopped or '', updates=step,
                continuation=dict(mode='weights_only_fresh_optimizer', parent_step=resume_manifest['step'],
                                  parent_checkpoint=c['resume_checkpoint']) if resume_manifest is not None else None,
                termination_reason=stopped or ('early_stopping' if early_stopped else 'step_or_epoch_limit'),
                metrics=metrics, checkpoint_path=best_path, best_validation_iou=best if best_path else None,
                checkpoint_manifest_binding=dict(bytes=len(manifest_raw), sha256=hashlib.sha256(manifest_raw).hexdigest()) if manifest_raw else None,
                physical_forwards=experiment.forwards,
                architecture=dict(controller=experiment.config['heating']['controller'],
                    heating_strategy=experiment.config['heating']['closed_loop_strategy'],
                    reconstruction=experiment.config['reconstruction']),
                comparison_settings=dict(camera=experiment.config['camera'], defects=experiment.config['defects'],
                    simulator=experiment.config['simulator'], training=experiment.config['training'],
                    mean_flux=experiment.config['heating']['mean_flux'], amplitude=experiment.config['heating']['amplitude'],
                    passes=experiment.config['heating']['closed_loop_passes']),
                qualification='Local FV development validation; not held-out, Ansys or experimental accuracy')


def infer(experiment, request, directory, gate):
    import numpy as np
    import torch
    from automation.studio_training_core import load_checkpoint, load_arrays, digest_tensor
    c = experiment.config
    temporal = getattr(experiment, 'temporal', False)
    path = Path(c['inference']['checkpoint'])
    manifest_raw = path.read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != request['checkpoint_sha256']:
        raise RuntimeError('Checkpoint manifest changed since dispatch')
    manifest = json.loads(manifest_raw)
    load_checkpoint(experiment, path, manifest=manifest)
    state_before = {k: digest_tensor(v) for k, v in experiment.decoder.state_dict().items()}
    target = None
    with torch.no_grad():
        if c['inference']['input_path']:
            data = load_arrays(c['inference']['input_path'])
            if temporal:
                required = ('sequence_features', 'sequence_times_s', 'sequence_heating')
                if any(k not in data for k in required) or any(data[k].dtype != np.float32 for k in required):
                    raise ValueError('Temporal inference requires float32 sequence_features, sequence_times_s and sequence_heating; legacy eight-frame NPZ is incompatible')
                tensors = [torch.from_numpy(data[k]).to(experiment.device) for k in required]
                if any(not np.array_equal(t.cpu().numpy(), data[k]) for k, t in zip(required, tensors)):
                    raise RuntimeError('Timed input transfer differs')
                experiment.decode_sequence(*tensors)
                experiment.sequence_features, experiment.sequence_times, experiment.sequence_heating = tensors
                features = tensors[0][:, -8:]
                features = torch.nn.functional.pad(features, (0, 0, 0, 0, max(0, 8-features.shape[1]), 0))
            else:
                features = None
            features_np = data.get('features')
            n = c['simulator']['nxy']
            if not temporal and (features_np is None or features_np.dtype != np.float32 or features_np.ndim != 4
                    or features_np.shape[1:] != (8, n, n) or not 1 <= len(features_np) <= 32
                    or not np.isfinite(features_np).all()):
                raise ValueError('Input NPZ requires finite float32 features [B,8,N,N], B1..32, matching camera preprocessing')
            if not temporal:
                features = torch.from_numpy(features_np).to(experiment.device)
            if not temporal and not np.array_equal(features.cpu().numpy(), features_np):
                raise RuntimeError('Input transfer differs')
        else:
            target = experiment.targets([0], 'inference')
            features, heating_fields = experiment.observe(target, [c['inference']['noise_seed']], c['inference']['noise_seed'])
        gate()
        logits = experiment.predict(features) if hasattr(experiment, 'predict') else experiment.decoder(features)
        probability = logits.sigmoid()[:, 0]
        if any(digest_tensor(v) != state_before[k] for k, v in experiment.decoder.state_dict().items()):
            raise RuntimeError('Inference changed the frozen decoder')
        result = dict(status='completed', specimens=len(features), checkpoint_path=str(path),
                      metrics=dict(physical_forwards=experiment.forwards))
        if target is not None:
            result['metrics']['footprint_iou' if getattr(experiment, 'footprint', False) else 'voxel_iou'] = float(experiment.iou(probability, target).mean())
        arrays = dict(features=features.cpu().numpy(), probability=probability.cpu().numpy())
        if temporal:
            arrays.update(sequence_features=experiment.sequence_features.cpu().numpy(),
                          sequence_times_s=experiment.sequence_times.cpu().numpy(),
                          sequence_heating=experiment.sequence_heating.cpu().numpy())
            result['acquisition_contract'] = 'studio_timed_sequence_v1'
            result['observations'] = int(experiment.sequence_features.shape[1])
            result['external_timing_transfer_unvalidated'] = bool(c['inference']['input_path'])
        from automation.studio_training_core import reconstruction_feedback
        maps = reconstruction_feedback(logits)
        arrays['predicted_defect_projection'] = maps[:, 0].cpu().numpy()
        arrays['predicted_entropy_projection'] = maps[:, 1].cpu().numpy()
        result['uncertainty_qualification'] = 'Depth-mean binary entropy; not calibrated confidence or epistemic uncertainty'
        sim = c['simulator']
        arrays['specimen_dimensions_mm'] = np.array([sim['width_mm'], sim['height_mm'], sim['thickness_mm']], dtype=np.float32)
        arrays['voxel_spacing_mm'] = np.array([sim['width_mm']/sim['nxy'], sim['height_mm']/sim['nxy'], sim['thickness_mm']/sim['nz']], dtype=np.float32)
        result['specimen_dimensions_mm'] = arrays['specimen_dimensions_mm'].tolist()
        if sim['size_mode'] == 'dimension_aware':
            training_sim = manifest['config']['simulator']
            result['size_transfer_unvalidated'] = any(sim[k] != training_sim[k] for k in ('width_mm', 'height_mm', 'thickness_mm'))
        if c['heating']['kind'] == 'policy_closed_loop' and target is not None:
            arrays['heating_fields'] = heating_fields.cpu().numpy()
            arrays['pass_probability'] = torch.stack([x.sigmoid()[:, 0] for x in experiment.loop_logits], 1).cpu().numpy()
            result['loop_trace'] = experiment.loop_trace
            if experiment.loop_feedback:
                arrays['policy_feedback_maps'] = torch.stack(experiment.loop_feedback, 1).cpu().numpy()
        if target is not None:
            arrays['ground_truth'] = experiment.supervision_target(target).cpu().numpy() if getattr(experiment, 'footprint', False) else target.cpu().numpy()
        footprint = getattr(experiment, 'footprint', False)
        result['output_target'] = 'footprint' if footprint else 'volume'
        if footprint:
            arrays['output_target'] = np.array('footprint')
            result['uncertainty_qualification'] = 'Pixelwise binary entropy; not calibrated confidence or epistemic uncertainty'
            arrays.pop('voxel_spacing_mm', None)
            result['geometry_qualification'] = 'XY defect footprint only; singleton output axis is not physical depth. No thickness or internal-shape estimate.'
        else:
            from automation.studio_wall_loss import summarize_wall_loss
            nominal = np.ones_like(arrays['probability'], dtype=bool)
            arrays['nominal_specimen_mask'] = nominal
            predicted_wall = summarize_wall_loss(arrays['probability'] >= c['reconstruction']['threshold'],
                                                 sim['thickness_mm'], nominal, gate)
            arrays.update({'predicted_'+key: value for key, value in predicted_wall.items()})
            result['metrics']['minimum_remaining_material_mm'] = float(predicted_wall['remaining_material_mm'].min())
            result['metrics']['maximum_surface_connected_loss_mm'] = float(predicted_wall['surface_loss_mm'].max())
            result['wall_reference'] = 'Known nominal specimen; surface-connected loss separated from enclosed cavities by6-connectivity. Thicknesses are voxel-derived, not certified measurements.'
            if target is not None:
                truth_wall = summarize_wall_loss(arrays['ground_truth'], sim['thickness_mm'], nominal, gate)
                arrays.update({'truth_'+key: value for key, value in truth_wall.items()})
                result['metrics']['remaining_material_mae_mm'] = float(np.abs(predicted_wall['remaining_material_mm']-truth_wall['remaining_material_mm']).mean())
        np.savez_compressed(directory/'prediction.npz', **arrays)
    gate()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    images = [arrays['features'][0, -1], arrays['probability'][0].max(0),
              arrays['ground_truth'][0].max(0) if target is not None else arrays['probability'][0, len(probability[0])//2]]
    titles = ['Last measured feature', 'Predicted defect footprint', 'Ground truth: Z projection' if target is not None else 'Predicted mid-depth slice']
    for axis, data, title in zip(axes, images, titles):
        pic = axis.imshow(data, origin='lower', cmap='inferno', extent=(0, sim['width_mm'], 0, sim['height_mm']))
        axis.set_xlabel('X (mm)')
        axis.set_ylabel('Y (mm)')
        axis.set_title(title, fontsize=10)
        fig.colorbar(pic, ax=axis, shrink=.7)
    fig.suptitle('Studio inference | '+c['reconstruction']['kind']+' | '+c['camera']['kind']+' | '+
                 ' x '.join(str(v) for v in arrays['specimen_dimensions_mm'])+' mm', fontsize=12)
    fig.savefig(directory/'prediction.png', dpi=140)
    with PdfPages(directory/'prediction.pdf') as pdf:
        pdf.savefig(fig)
        if not getattr(experiment, 'footprint', False):
            wall_fig, wall_axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
            for row, prefix in enumerate(('predicted', 'truth')):
                for axis, key, label in zip(wall_axes[row],
                        ('surface_loss_mm', 'internal_void_mm', 'remaining_material_mm'),
                        ('Surface-connected loss (mm)', 'Enclosed void equivalent (mm)', 'Remaining material (mm)')):
                    if prefix+'_surface_loss_mm' not in arrays:
                        axis.axis('off')
                        continue
                    pic = axis.imshow(arrays[prefix+'_'+key][0], origin='lower', cmap='inferno',
                                      vmin=0, vmax=sim['thickness_mm'],
                                      extent=(0, sim['width_mm'], 0, sim['height_mm']))
                    axis.set_title(prefix.capitalize()+': '+label, fontsize=9)
                    axis.set_xlabel('X (mm)')
                    axis.set_ylabel('Y (mm)')
                    wall_fig.colorbar(pic, ax=axis, shrink=.7)
            wall_fig.suptitle('Nominal wall reference: '+str(sim['thickness_mm'])+
                             ' mm | voxel-derived, not a certified thickness measurement', fontsize=11)
            pdf.savefig(wall_fig)
            wall_fig.savefig(directory/'wall_loss.png', dpi=140)
            plt.close(wall_fig)
            gate()
            from automation.studio_volume_report import comparison_figure
            volume_fig, volume_metrics = comparison_figure(arrays['probability'][0],
                arrays['ground_truth'][0] if target is not None else None,
                arrays['specimen_dimensions_mm'], c['reconstruction']['threshold'], gate)
            try:
                gate()
                pdf.savefig(volume_fig, bbox_inches='tight')
                gate()
                volume_fig.savefig(directory/'comparison_3d.png', dpi=150, bbox_inches='tight')
                gate()
                result['comparison_3d'] = volume_metrics
            finally:
                plt.close(volume_fig)
    plt.close(fig)
    result['qualification'] = 'First specimen shown. Synthetic inference sample if no external features supplied.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    directory = args.request.resolve().parent
    request = json.loads(args.request.read_text(encoding='utf-8'))
    from automation.studio_workbench_schema import validate_config
    config = validate_config(request['config'])
    request['config'] = config
    started = time.monotonic()
    try:
        gate = Gate(request, directory)
        gate()
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(config['training']['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        from automation.studio_training_core import Experiment
        experiment = Experiment(config, gate)
        resume_manifest = None
        if request['kind'] == 'training' and config['training']['resume_checkpoint']:
            from automation.studio_training_core import load_checkpoint
            path = Path(config['training']['resume_checkpoint'])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != request['checkpoint_sha256']:
                raise RuntimeError('Continuation checkpoint manifest changed since dispatch')
            resume_manifest = json.loads(raw)
            parent_config = validate_config(resume_manifest['config'])
            keys = ('heating', 'reconstruction', 'camera', 'simulator')
            if not config['training']['allow_defect_finetuning']:
                keys += ('defects',)
            if any(config[k] != parent_config[k] for k in keys):
                raise ValueError('Continuation pipeline differs from checkpoint')
            load_checkpoint(experiment, path, manifest=resume_manifest)
        result = train(experiment, directory, gate, resume_manifest) if request['kind'] == 'training' else infer(experiment, request, directory, gate)
        gate.verify_sources()
    except Stopped as error:
        result = dict(status='stopped', error=str(error))
    except Exception as error:
        import traceback
        traceback.print_exc()
        result = dict(status='failed', error=str(error))
    result.update(elapsed_seconds=time.monotonic()-started, id=request['id'])
    with (directory/'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(event='result', **result), allow_nan=False), flush=True)
    return 1 if result['status'] == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
