"""Stdlib-only Studio catalog; validation never loads models or executes paths.

Mechanical is a valid selection, not permission to start a local training job.
The training/start boundary must reject that MCP-only backend.
"""
from copy import deepcopy
import math


_PROTOCOL = 'automation/noisy_heating_protocol.py'
_MODELS = 'automation/volumetric_accuracy_models.py'
_CAMERA = 'automation/lwir_camera.py'
_PHYSICS = 'automation/volumetric_thermal.py'
_GEOMETRY = 'automation/volumetric_geometry.py'
_CORE = 'automation/studio_training_core.py'
_TRAINING = 'automation/studio_training_worker.py'
_FAMILIES = ('buried_ellipsoid', 'buried_box', 'tilted_ellipsoid',
             'dual_void', 'rear_pocket', 'undercut')
_WALL_FAMILIES = ('rear_thinning', 'rear_pitting')

_HELP = {
    'kind': 'Select the implementation used by this pipeline stage.',
    'mean_flux': 'Spatial mean absorbed flux as a fraction of 10000 W/m2; energy is 25 times this value in joules.',
    'amplitude': 'Dimensionless scale of mean-centered tanh heating patterns; bounded by min(mean, 1-mean)/2.',
    'policy_width': 'Hidden feature channels in the Studio HeatingNetwork; default 12, not the archived policy class.',
    'random_grid': 'Coarse random heating cells per axis before nearest-neighbor resizing.',
    'closed_loop_passes': 'Adaptive heating/readout/reconstruction cycles after the probe, 1 to 6; 40 initial steps plus 20 per pass, at most 1.6 seconds. Applies only to continuing closed-loop mode.',
    'loss': 'Supervised voxel objective: soft IoU plus weighted BCE, or baseline Dice plus weighted BCE.',
    'threshold': 'Void probability cutoff used for binary reconstruction and IoU.',
    'white_noise_K': 'Gaussian camera white-noise standard deviation in kelvin; distinct from AITCC NETD.',
    'height': 'Sensor output height in pixels, independent of the specimen simulation grid.',
    'width': 'Sensor output width in pixels, independent of the specimen simulation grid.',
    'pixel_pitch_um': 'Positive detector pixel pitch in micrometres; sets optical field of view.',
    'wavelength_min_um': 'Positive lower LWIR integration wavelength in micrometres; below the upper bound.',
    'wavelength_max_um': 'Upper LWIR integration wavelength in micrometres; above the lower bound.',
    'spectral_points': 'Number of quadrature wavelengths for band-integrated radiance.',
    'focal_length_mm': 'Positive lens focal length in millimetres; determines field of view.',
    'specimen_width_mm': 'Fixed-mode default50mm. Dimension-aware mode derives actual camera specimen width from Simulator > Width mm.',
    'specimen_height_mm': 'Fixed-mode default50mm. Dimension-aware mode derives actual camera specimen height from Simulator > Height mm.',
    'specimen_height_fraction': 'Positive fraction of sensor height occupied by the projected specimen.',
    'emissivity': 'Dimensionless surface emissivity in [0,1]; remaining radiance is reflected background.',
    'background_degC': 'Background radiometric temperature in degrees Celsius.',
    'optics_transmission': 'Positive dimensionless lens transmission, at most one.',
    'psf_sigma_pixels': 'Gaussian optical blur standard deviation in sensor pixels; zero disables blur.',
    'netd_K': 'AITCC equivalent temperature noise in kelvin, converted to radiance at reference temperature; not Gaussian white_noise_K.',
    'reference_degC': 'Reference temperature in degrees Celsius for the NETD radiance slope.',
    'bits': 'RAW code bit depth; differentiable camera output remains floating point.',
    'calibration_low_degC': 'Lower RAW calibration temperature in degrees Celsius; below the upper temperature.',
    'calibration_high_degC': 'Upper RAW calibration temperature in degrees Celsius; above the lower temperature.',
    'nominal_fps': 'Nominal sensor frames per second; does not change the frozen observation schedule.',
    'seed': 'Nonnegative reproducibility seed for this stage; does not resume historical state.',
    'nxy': 'Finite-volume cells per lateral axis across the fixed 50 mm specimen.',
    'nz': 'Finite-volume cells through specimen depth; geometry and materials remain frozen.',
    'device': 'Explicit tensor compute device; unavailable CUDA is an error, not automatic CPU fallback.',
    'batch_size': 'Logical specimens per optimizer update; CPU accumulates gradients from physical batches of at most eight.',
    'train_samples': 'Number of freshly generated training specimens; no historical dataset is resumed.',
    'validation_samples': 'Number of freshly generated development-validation specimens, not held-out accuracy.',
    'epochs': 'Maximum passes over the fresh training set, also limited by max_steps and runtime.',
    'max_steps': 'Maximum optimizer updates, also limited by epochs and the cooperative runtime budget.',
    'learning_rate': 'Decoder optimizer learning rate per update, between 1e-7 and 1.',
    'policy_learning_rate': 'Heating-network learning rate per update for learned open-loop or recursive heating.',
    'weight_decay': 'Optimizer weight-decay coefficient; AdamW decouples decay, Adam uses its L2 penalty.',
    'optimizer': 'AdamW or Adam optimizer for decoder and, when adaptive, heating-network parameters.',
    'gradient_clip': 'Maximum global gradient norm before updates; zero disables clipping, not finite-gradient checks.',
    'validation_every': 'Optimizer updates between development-validation passes; final update also validates.',
    'runtime_s': 'Independent local cooperative runtime in seconds, default300 and at most21600 (six hours); checked between operations, not a hard process-kill deadline. Does not renew old campaigns.',
    'noise_seed': 'Seed for synthetic inference camera noise and nonadaptive random heating.',
    'width_mm': 'Physical specimen X extent in millimetres; dimension-aware mode only.',
    'height_mm': 'Physical specimen Y extent in millimetres; dimension-aware mode only.',
    'thickness_mm': 'Known original nominal wall thickness before corrosion, in millimetres; do not enter remaining thickness here. Thicker plates change diffusion time. Increase depth cells to resolve small defects.',
    'wall_thickness_weight': 'Optional normalized remaining-material thickness MAE loss weight, added to voxel loss; zero preserves the original objective. Surface-connected loss and enclosed cavities are still derived separately at inference.',
    'wall_loss_min_fraction': 'Minimum generated rear loss as a fraction of nominal thickness; only rear_thinning/rear_pitting. Equal min/max fixes uniform thinning severity, subject to voxel rounding.',
    'wall_loss_max_fraction': 'Maximum generated rear loss fraction, at most0.6 to keep the heated front intact; pits reach this sampled depth only at their centres.',
}


def _field(key, default, kind=None, low=None, high=None, step=None,
           options=(), help='', read_only=False):
    kind = kind or ('integer' if type(default) is int else 'number')
    result = dict(key=key, label=key.replace('_', ' ').capitalize(), type=kind,
                  default=default, min=low, max=high, step=step,
                  options=[dict(value=v, label={
                      'policy_cnn': 'Learned open-loop CNN',
                      'policy_recursive': 'Learned recursive CNN (2 passes)',
                      'policy_closed_loop': 'Learned continuing closed-loop CNN',
                      'recurrent_unet': 'Recurrent residual U-Net (timed sequence)',
                      'convlstm': 'ConvLSTM',
                      'simple': 'Original convolutional recurrence',
                  }.get(v, str(v).replace('_', ' '))) for v in options],
                  help=help or _HELP[key], sources=[])
    if read_only:
        result['readOnly'] = True
    return result


def _select(key, default, options, help=''):
    return _field(key, default, 'select', options=options, help=help)


def _group(id, title, help, sources, fields):
    for field in fields:
        field['sources'] = list(sources)
    return dict(id=id, title=title, help=help, sources=list(sources), fields=fields)


def catalog():
    """Return independent JSON-ready metadata and flat-per-group defaults.

    Numeric steps are UI increments, not quantization requirements. Source links
    are fixed relative documentation links, never import or execution targets.
    """
    groups = [
        _group('heating', 'Heating',
               'Fixed protocol counts [20,20,40,10,40,30], sample steps '
               '[30,35,85,90,135,140,150,160], dt 0.01 s: 8 heater-off '
               'observations and 8 preheat frames. Amplitude <= '
               'min(mean_flux,1-mean_flux)/2; commanded energy 25*mean_flux <= 24 J. '
               'policy_cnn selects both fields from the initial probe; policy_recursive '
               'selects the second field from the first pass readout. Two adaptive passes '
               'within the fixed protocol, not unlimited repeats. Both learn reconstruction loss, '
               'not a measured mutual-information objective. Continuing closed-loop uses '
               'persistent FV state and recurrent policy memory, 1 to 6 cycles after a probe; '
               'its schedule is 20 heat + 20 off initial steps then 10 heat + 10 off per pass.',
               [_CORE, _PROTOCOL, 'automation/studio_stateful_thermal.py', 'automation/studio_temporal_models.py'], [
                   _select('kind', 'uniform', ('uniform', 'random_steps', 'structured', 'policy_cnn', 'policy_recursive', 'policy_closed_loop'),
                           help='Fixed patterns, learned open-loop, two-pass replay, or continuing stateful closed-loop heating. Continuing mode updates reconstruction each pass. Learned policies require matching trained weights; a fresh policy is untrained.'),
                   _field('mean_flux', .6, low=.1, high=.8, step=.01),
                   _field('amplitude', .2, low=0, high=.25, step=.01),
                   _field('policy_width', 12, low=1, high=256, step=1),
                   _field('random_grid', 5, low=1, high=50, step=1),
                   _field('closed_loop_passes', 6, low=1, high=6, step=1),
                   _select('reconstruction_feedback', False, (False, True),
                           'Continuing closed-loop only: previous predicted depth-mean defect probability and binary entropy guide the next heat map. Differentiable, not calibrated confidence; requires a new matching checkpoint.'),
                   _select('controller', 'simple', ('simple', 'convlstm'),
                           'Continuing mode: original recurrence or published ConvLSTM gates with explicit time inputs. New architecture requires new compatible weights.'),
                   _select('closed_loop_strategy', 'learned', ('learned', 'uniform', 'random_steps', 'structured'),
                           'Continuing schedule comparator. All choices keep probe, pulse durations, camera observations and spatial mean heating equal. Uniform/random/structured do not use controller decisions.'),
               ]),
        _group('reconstruction', 'Reconstruction',
               'Legacy models use eight rolling thermal channels. Recurrent residual U-Net uses '
               'individual timed observations and explicit specimen-owned memory at24/48/72 '
               'channels. Attention and encoder skips are ablations; no simulator bypass. '
               'New architectures require new compatible weights.',
               [_MODELS, _CORE, _PROTOCOL, 'automation/studio_temporal_models.py'], [
                   _select('kind', 'multiscale', ('multiscale', 'compact', 'recurrent_unet')),
                   _select('output_target', 'volume', ('volume', 'footprint'),
                           'Footprint: recurrent U-Net predicts one XY mask, supervised by any defect along depth. Physics and geometry stay 3D. No depth or wall-thickness estimate; new weights required.'),
                   _select('temporal_memory', 'convlstm', ('convlstm', 'none'),
                           'Recurrent U-Net only. Three ConvLSTM states at 24/48/72 channels retain observed history; none is the frame-wise ablation. Reset for each specimen batch.'),
                   _select('temporal_attention', False, (False, True),
                           'Recurrent U-Net only. Four-head attention across acquired frames at each coarse spatial location; residual attention/FFN paths. No future observations, at most14 frames.'),
                   _select('encoder_skips', True, (False, True),
                           'Recurrent U-Net only: additive encoder-to-decoder feature skips. Internal residual CNN/3D blocks remain. No bypass around physical acquisition.'),
                   _select('heating_history', False, (False, True),
                           'Recurrent U-Net only. Include last applied spatial heating field at each observation, alongside actual time/interval and known size. Instrument metadata, never hidden simulator state.'),
                   _select('loss', 'soft_iou', ('soft_iou', 'baseline')),
                   _select('pass_loss', 'equal', ('equal', 'final_dominant'),
                           'Continuing closed-loop only. Equal averages completed-pass losses. Final dominant weights the final pass against the mean earlier-pass loss, without detaching earlier acquisition gradients. Applies to training and validation loss; IoU still uses the final prediction.'),
                   _field('early_pass_weight', .1, low=0, high=1, step=.05,
                          help='Final dominant: (final loss + weight * mean earlier loss)/(1 + weight). Default0.1 gives final90.9% and all earlier passes together9.1%. Zero selects final-only. One pass uses its loss unchanged.'),
                   _field('wall_thickness_weight', 0., low=0, high=10, step=.05),
                   _field('threshold', .5, low=0, high=1, step=.01),
               ]),
        _group('camera', 'Camera',
               'Gaussian is the efficient default; optional AITCC is an estimated, '
               'uncalibrated LWIR model. All settings are flat. Physical specimen '
               'width and height use50mm in fixed mode, or derive from Simulator dimensions '
               'and auto-fit the sensor frame in dimension-aware mode.',
               [_CORE, _CAMERA, _PHYSICS], [
                   _select('kind', 'gaussian', ('ideal', 'gaussian', 'aitcc')),
                   _field('white_noise_K', .01, low=0, high=1, step=.001),
                   _field('height', 720, low=1, high=2160, step=1),
                   _field('width', 1280, low=1, high=3840, step=1),
                   _field('pixel_pitch_um', 12., low=0, step=.1),
                   _field('wavelength_min_um', 8., low=0, high=100, step=.1),
                   _field('wavelength_max_um', 14., low=0, high=100, step=.1),
                   _field('spectral_points', 64, low=8, high=256, step=1),
                   _field('focal_length_mm', 36.13, low=0, step=.01),
                   _field('specimen_width_mm', 50., low=50, high=50, read_only=True),
                   _field('specimen_height_mm', 50., low=50, high=50, read_only=True),
                   _field('specimen_height_fraction', .8, low=0, high=1, step=.01),
                   _field('emissivity', .85, low=0, high=1, step=.01),
                   _field('background_degC', 25., low=-100, high=500, step=1),
                   _field('optics_transmission', .9, low=0, high=1, step=.01),
                   _field('psf_sigma_pixels', 1., low=0, high=8, step=.1),
                   _field('netd_K', .05, low=0, high=1, step=.001),
                   _field('reference_degC', 25., low=-100, high=500, step=1),
                   _field('bits', 14, low=8, high=24, step=1),
                   _field('calibration_low_degC', 0., low=-100, high=500, step=1),
                   _field('calibration_high_degC', 100., low=-100, high=500, step=1),
                   _field('nominal_fps', 30., low=0, step=1),
               ]),
        _group('defects', 'Defect Generation',
               'Seeded volumetric families plus opt-in rear thinning/pitting relative to the nominal specimen. Front heating face remains intact.', [_CORE, _GEOMETRY, 'automation/studio_wall_loss.py'], [
                   _select('kind', 'volumetric', ('volumetric',)),
                   _field('families', list(_FAMILIES), 'multiselect', options=_FAMILIES+_WALL_FAMILIES+('narrow_tall', 'narrow_buried'),
                          help='Choose one or more distinct volumetric defect families.'),
                   _field('seed', 20261007, low=0, high=2**32-1, step=1),
                   _field('wall_loss_min_fraction', .1, low=.05, high=.6, step=.01),
                   _field('wall_loss_max_fraction', .6, low=.05, high=.6, step=.01),
               ]),
        _group('simulator', 'Simulator',
               'Original fixed-size physics is preserved; dimension-aware companion uses the selected physical size with the same FV equations/materials. '
               'grid cells nxy^2*nz < 50000. Protocol dt is fixed at 0.01 s. '
               'Mechanical is MCP-only: training/start must reject this selection; '
               'the catalog does not launch Mechanical or authorize experiments.',
               [_PHYSICS, _GEOMETRY, _PROTOCOL, 'automation/studio_dimensions.py'], [
                   _select('kind', 'fv', ('fv', 'mechanical')),
                   _select('size_mode', 'fixed', ('fixed', 'dimension_aware'),
                           help='Dimension-aware mode uses a new size-conditioned checkpoint contract, matching physical cell sizes and camera framing. Fixed checkpoints remain50x50x3mm.'),
                   _field('width_mm', 50., low=10, high=100, step=1),
                   _field('height_mm', 50., low=10, high=100, step=1),
                   _field('thickness_mm', 3., low=1, high=20, step=.1),
                   _field('nxy', 50, low=8, high=50, step=1),
                   _field('nz', 16, low=8, high=19, step=1),
                   _select('dt_s', .01, (.01,), 'Frozen protocol time step in seconds.'),
               ]),
        _group('training', 'Training',
               'Independent local training jobs, default 300 seconds and at most six hours; no historical '
               'resume or renewal of historical budgets. CPU workers use physical '
               'batches <= 8 with gradient accumulation for logical batch 32. '
               'Mechanical must be rejected by training/start as MCP-only.',
               [_TRAINING, _CORE, _MODELS, _PROTOCOL], [
                   _select('device', 'cuda', ('cuda', 'cpu')),
                   _field('resume_checkpoint', '', 'text', help='Optional accepted Studio checkpoint. Continue saved weights with a NEW optimizer, RNG, clock and output directory; not exact optimizer-state resume. Pipeline must match.'),
                   _select('allow_defect_finetuning', False, (False, True), help='Explicitly allow a changed supervised defect distribution when continuing weights. Architecture, camera, heating and physics must still match.'),
                   _field('batch_size', 32, low=1, high=32, step=1),
                   _field('physical_batch_size', 2, low=1, high=8, step=1,
                          help='Recurrent U-Net: specimens processed simultaneously, up to8 within existing device/cell-step bounds. Logical batch uses gradient accumulation. Larger values may improve throughput but need a short resource check first; GPU memory not automatically qualified, no OOM retry. Default2 preserves old behavior.'),
                   _field('train_samples', 64, low=1, high=100000, step=1,
                          help='Geometry cases per epoch. Step and runtime limits may stop before an epoch completes.'),
                   _field('validation_samples', 16, low=1, high=2048, step=1,
                          help='Fixed independent validation cases; larger sets consume more of the run time.'),
                   _select('fresh_geometry_each_epoch', False, (False, True),
                           'Use a new deterministic training geometry namespace each epoch; validation remains fixed.'),
                   _field('early_stopping_patience', 10, low=0, high=10000, step=1,
                          help='Stop after this many validation checks without sufficient IoU improvement; zero disables.'),
                   _field('early_stopping_min_delta', .001, low=0, high=1, step=.001,
                          help='Absolute IoU improvement required to reset patience; .001 means 0.1 percentage point.'),
                   _field('epochs', 10, low=1, high=10000, step=1),
                   _field('max_steps', 100, low=1, high=100000, step=1),
                   _field('learning_rate', .0003, low=1e-7, high=1, step=1e-7),
                   _field('policy_learning_rate', .001, low=1e-7, high=1, step=1e-7),
                   _field('weight_decay', .0001, low=0, high=1, step=.0001),
                   _select('optimizer', 'adamw', ('adamw', 'adam')),
                   _field('gradient_clip', 1., low=0, step=.1),
                   _field('validation_every', 10, low=1, high=100000, step=1),
                   _field('runtime_s', 300, low=10, high=21600, step=1),
                   _field('seed', 42, low=0, high=2**32-1, step=1),
               ]),
        _group('inference', 'Inference',
               'Paths are inert text, not executable code. Inference must check '
               'input/checkpoint compatibility before loading; old 18-channel '
               'weights are not directly compatible with this 8-channel protocol.',
               [_CORE, _TRAINING, _MODELS, _PROTOCOL], [
                   _field('checkpoint', '', 'text', help='Compatible inference checkpoint path; not a training resume.'),
                   _field('input_path', '', 'text', help='Inference input path; validation does not read or execute it.'),
                   _field('noise_seed', 123, low=0, high=2**32-1, step=1),
               ]),
    ]
    return dict(groups=groups, defaults={g['id']: {
        f['key']: deepcopy(f['default']) for f in g['fields']} for g in groups})


def _normalize(value, field, path):
    kind = field['type']
    if kind in ('integer', 'number'):
        if type(value) not in (int, float) or (kind == 'integer' and type(value) is not int):
            raise ValueError(f'{path}: expected {kind}')
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f'{path}: must be finite')
        if ((field['min'] is not None and value < field['min']) or
                (field['max'] is not None and value > field['max'])):
            raise ValueError(f'{path}: outside supported bounds')
        return int(value) if kind == 'integer' else float(value)
    if kind == 'text':
        if type(value) is not str:
            raise ValueError(f'{path}: expected text')
        return value
    options = [o['value'] for o in field['options']]
    if kind == 'select':
        if not any(type(value) is type(v) and value == v for v in options):
            raise ValueError(f'{path}: unknown or incorrectly typed option')
        return value
    if (type(value) is not list or not value or
            any(type(v) is not str or v not in options for v in value) or
            len(set(value)) != len(value)):
        raise ValueError(f'{path}: expected nonempty list of distinct options')
    return list(value)


def validate_config(config):
    """Deep-fill a partial configuration; raise ValueError on invalid input.

    No coercion of strings/bools to numbers, no input mutation, and no I/O.
    Backend admission, checkpoint loading and training remain caller duties.
    """
    schema = catalog()
    result = schema['defaults']
    if type(config) is not dict or any(g not in result for g in config):
        raise ValueError('config: expected object with known groups only')
    for group in schema['groups']:
        name = group['id']
        supplied = config.get(name, {})
        fields = {f['key']: f for f in group['fields']}
        if type(supplied) is not dict or any(k not in fields for k in supplied):
            raise ValueError(f'{name}: expected flat object with known keys only')
        for key, field in fields.items():
            value = supplied.get(key, result[name][key])
            result[name][key] = _normalize(value, field, f'{name}.{key}')
    heat = result['heating']
    rec = result['reconstruction']
    if rec['pass_loss'] != 'equal' and heat['kind'] != 'policy_closed_loop':
        raise ValueError('Final-dominant pass loss requires continuing closed-loop heating')
    if rec['output_target'] == 'footprint' and (rec['kind'] != 'recurrent_unet' or rec['wall_thickness_weight'] != 0):
        raise ValueError('Footprint requires recurrent U-Net and zero wall-thickness loss weight')
    if rec['kind'] == 'recurrent_unet' and heat['kind'] != 'policy_closed_loop':
        raise ValueError('Recurrent U-Net requires the continuing closed-loop observation schedule')
    if heat['kind'] != 'policy_closed_loop' and (heat['controller'] != 'simple' or heat['closed_loop_strategy'] != 'learned'):
        raise ValueError('Controller and schedule comparators require continuing closed-loop heating')
    if heat['reconstruction_feedback'] and heat['closed_loop_strategy'] != 'learned':
        raise ValueError('Reconstruction feedback applies only to learned heating')
    if heat['reconstruction_feedback'] and heat['kind'] != 'policy_closed_loop':
        raise ValueError('Reconstruction feedback requires continuing closed-loop heating')
    if heat['amplitude'] > min(heat['mean_flux'], 1-heat['mean_flux']) / 2:
        raise ValueError('heating.amplitude: must be <= min(mean_flux,1-mean_flux)/2')
    if 25 * heat['mean_flux'] > 24:
        raise ValueError('heating.mean_flux: commanded energy exceeds 24 J')
    sim = result['simulator']
    if any(f.startswith('narrow_') for f in result['defects']['families']) and (
            sim['nxy'] != 50 or not 8 <= sim['nz'] <= 19):
        raise ValueError('Narrow families require50x50 lateral cells and8..19 depth cells; normalized geometry scales to physical specimen')
    if result['defects']['wall_loss_min_fraction'] > result['defects']['wall_loss_max_fraction']:
        raise ValueError('Wall-loss minimum fraction must not exceed maximum')
    if sim['size_mode'] == 'fixed' and (sim['width_mm'], sim['height_mm'], sim['thickness_mm']) != (50., 50., 3.):
        raise ValueError('Choose dimension_aware size mode before changing physical dimensions')
    area = sim['width_mm']*sim['height_mm']*1e-6
    heated_s = .2+.1*heat['closed_loop_passes'] if heat['kind'] == 'policy_closed_loop' else 1.
    if area*10000*heat['mean_flux']*heated_s > 24:
        raise ValueError('Specimen area/heating schedule exceeds24J; lower mean flux or pass count')
    if sim['nxy'] ** 2 * sim['nz'] >= 50000:
        raise ValueError('simulator: grid must contain fewer than 50000 cells')
    camera = result['camera']
    for key in ('pixel_pitch_um', 'focal_length_mm', 'nominal_fps',
                'specimen_height_fraction', 'optics_transmission', 'wavelength_min_um'):
        if camera[key] <= 0:
            raise ValueError(f'camera.{key}: must be positive')
    if camera['wavelength_min_um'] >= camera['wavelength_max_um']:
        raise ValueError('camera: wavelength band must increase')
    if camera['calibration_low_degC'] >= camera['calibration_high_degC']:
        raise ValueError('camera: calibration range must increase')
    return result


def comparison_plan(config):
    """Inert recipes only: no dispatch, path access, model loads or science."""
    import hashlib
    import json
    base = validate_config(config)
    if base['simulator']['kind'] != 'fv':
        raise ValueError('Comparison recipes require local FV; Mechanical is MCP-only')
    base['heating'].update(kind='policy_closed_loop', controller='convlstm',
                           closed_loop_strategy='learned', reconstruction_feedback=False)
    base['reconstruction'].update(kind='recurrent_unet', output_target='volume', temporal_memory='convlstm',
        temporal_attention=False, encoder_skips=True, heating_history=False)
    base['training'].update(resume_checkpoint='', early_stopping_patience=0)
    base['inference'].update(checkpoint='', input_path='')
    variants = [
        ('original', 'Original controller + rolling-frame decoder', {'controller': 'simple'}, {'kind': 'multiscale'}),
        ('controller', 'ConvLSTM controller + rolling-frame decoder', {}, {'kind': 'multiscale'}),
        ('recurrent', 'ConvLSTM controller + recurrent U-Net', {}, {}),
        ('attention', 'Add temporal attention', {}, {'temporal_attention': True}),
        ('metadata', 'Add applied heating history', {}, {'heating_history': True}),
        ('feedback', 'Add reconstruction feedback', {'reconstruction_feedback': True}, {}),
        ('no_memory', 'Remove decoder temporal memory', {}, {'temporal_memory': 'none'}),
        ('no_skips', 'Remove encoder-to-decoder skips', {}, {'encoder_skips': False}),
        ('uniform', 'Recurrent U-Net + uniform heating', {'closed_loop_strategy': 'uniform'}, {}),
        ('random', 'Recurrent U-Net + random heating', {'closed_loop_strategy': 'random_steps'}, {}),
        ('structured', 'Recurrent U-Net + structured heating', {'closed_loop_strategy': 'structured'}, {}),
    ]
    runs = []
    for id, label, heating, reconstruction in variants:
        value = deepcopy(base)
        value['heating'].update(heating)
        value['reconstruction'].update(reconstruction)
        value = validate_config(value)
        binding = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        runs.append(dict(id=id, label=label, config=value, config_sha256=binding))
    sim, heat = base['simulator'], base['heating']
    return dict(schema='studio_comparison_plan_v1', dispatched=False, runs=runs,
        observations=2+2*heat['closed_loop_passes'], duration_s=.4+.2*heat['closed_loop_passes'],
        commanded_energy_J=sim['width_mm']*sim['height_mm']*1e-6*10000*heat['mean_flux']*(.2+.1*heat['closed_loop_passes']),
        qualification='Manual independent jobs; equal configured schedule, geometry/noise seeds and update caps. '
            'Fresh weights, early stopping disabled. Runtime/STOP may reduce actual updates: check terminal receipts. '
            'Development validation only; no held-out benchmark or improvement established.')
