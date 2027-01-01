"""
Command-line inference tool.

python -m moge4d.scripts.infer \
    --output infer_output/moge4d \
    --pretrained pretrained/model.pt \
    input --path test_videos/DAVIS/car-turn --slice 0:100:1 \
    recon4d --source support_frames --confidence 0.9
"""

import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from pathlib import Path
from contextlib import ExitStack
import math
import logging
import gc

from typing import *
import json
import warnings

import cv2
import numpy as np
np.seterr(all='ignore')
import torch
from PIL import Image
from tqdm import tqdm
import trimesh
import trimesh.visual
import click
import imageio
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from tqdm import trange

from ..model import MoGe4DModel, InferenceSession
from ..utils.io import save_glb, save_ply, read_image, write_point_map, write_depth, write_image, read_video, read_image_folder, write_video, video_writer, write_probability_map, write_normal_map, colorize_depth_maps
from ..utils.torch_utils import to_numpy, to_device_dtype
from ..utils.visualization import colorize_trajectories_pt, simple_shading_torch
from ..utils.torch_utils import rank_cutoff
from ..utils.visualization.panels import VideoQueryPanel
from ..utils.geometry_torch import sigmoid_remap, tangent_to_2dgs, point_map_edge, point_map_tangent_edge
from ..utils.geometry_numpy import sigmoid_remap_np
from ..utils.toolbox import timeit
from ..utils.visualization.options import PANEL_BACKGROUND_COLOR, RenderOptions, ViewMotion, world_render_options
from ..utils.visualization.camera import compute_scene_center_and_scale, animated_camera_extrinsics
from ..utils.visualization.panels import diagonal_region_map, compose_source_preview_strip, draw_image_border
from ..utils.visualization.image import crop_to_fill
from ..utils.visualization.camera import harmonic_depth_statistics, follow_camera_trajectory, smooth_camera_extrinsics as _smooth_camera_extrinsics
from ..utils.visualization.reconstruction import GaussianCovariances, render_recon3d
from ..utils.visualization.options import ReconstructionRenderOptions, reconstruction_render_options
from ..utils.visualization.voxel import voxel_reduce, voxel_reduce_numpy
from ..utils.visualization.rendering import camera_trajectory_overlay, tracking_point_overlay, line_overlay, trajectory_segments, ground_grid_height, project_ground_grid, blend_ground_grid, overlay_ground_grid


logger = logging.getLogger(__name__)

torch.backends.cudnn.benchmark = False


def _setup_logging():
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] [%(levelname)s] %(message)s',
    )


def _parse_frame_slice(frame_slice: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
    try:
        slice_parts = tuple(map(lambda x: int(x) if x else None, frame_slice.split(':')))
        return slice_parts + (None,) * (3 - len(slice_parts))
    except ValueError:
        raise ValueError(f'Invalid frame slice: {frame_slice}. Expected format is "{{start}}:{{end}}:{{skip}}".')


def _mean_camera_extrinsics(extrinsics: np.ndarray) -> np.ndarray:
    """Average a sequence of world-to-camera extrinsics (N, 4, 4) into one pose.

    Camera centers are averaged and rotations are averaged then re-orthonormalized
    to the nearest rotation (SVD), so the result is centered on the whole
    trajectory rather than biased toward any single frame.
    """
    if len(extrinsics) == 1:
        return extrinsics[0]
    R = extrinsics[:, :3, :3]                        # world->cam
    t = extrinsics[:, :3, 3]
    R_c2w = np.transpose(R, (0, 2, 1))               # cam->world
    centers = -np.einsum('nij,nj->ni', R_c2w, t)     # camera centers in world
    center_m = centers.mean(0)
    R_w2c_m = utils3d.np.kabsch(R_c2w.mean(0)).T
    mean = np.eye(4, dtype=extrinsics.dtype)
    mean[:3, :3] = R_w2c_m
    mean[:3, 3] = -R_w2c_m @ center_m
    return mean


@torch.no_grad()
def _compute_scene_scale(results: dict[tuple[int, int], dict[str, torch.Tensor]], extrinsics: torch.Tensor | dict[int, torch.Tensor]) -> float:
    """Adapt tracking query bundles to the shared world-space scene-scale helper."""
    self_points_world = {source: maps['point_map_world'] for (source, target), maps in results.items() if source == target}
    return compute_scene_center_and_scale(self_points_world, extrinsics)[1]


def _trajectory_extent_mask(points_world: Sequence[np.ndarray], min_extent: float) -> np.ndarray:
    """Keep finite full-clip trajectories whose bounding-box diagonal is at least min_extent."""
    lower = np.full(points_world[0].shape, np.inf, dtype=np.float64)
    upper = np.full(points_world[0].shape, -np.inf, dtype=np.float64)
    valid = np.ones(points_world[0].shape[:-1], dtype=bool)
    # Accumulate per-trajectory bounds without stacking the time dimension.
    for frame_points in points_world:
        valid &= np.isfinite(frame_points).all(axis=-1)
        np.minimum(lower, frame_points, out=lower)
        np.maximum(upper, frame_points, out=upper)
    return valid & (np.linalg.norm(upper - lower, axis=-1) >= min_extent)


def _trajectory_segments(points_world: dict[int, np.ndarray], valid_masks: dict[int, np.ndarray], colors: dict[int, np.ndarray], camera_centers: np.ndarray, frame_time: float, options: RenderOptions) -> tuple[np.ndarray, np.ndarray]:
    """Keep the NumPy preparation interface used by demo and paper scripts."""
    vertices, attributes = trajectory_segments({source: torch.as_tensor(points) for source, points in points_world.items()}, {source: torch.as_tensor(mask) for source, mask in valid_masks.items()}, {source: torch.as_tensor(color) for source, color in colors.items()}, torch.as_tensor(camera_centers), frame_time, options)
    return vertices.numpy(), attributes.numpy()


def _require_gsplat():
    """Import gsplat or raise an actionable CLI error when Gaussian-splatting rendering is requested."""
    try:
        import gsplat
    except ImportError as exc:
        raise click.ClickException(
            'Gaussian splatting rendering (--render-mode gs) requires `gsplat>=1.4`. '
            'Install it with `pip install "gsplat>=1.4"` (or `pip install -e ".[demo]"`), '
            'or pass `--render-mode pcd` to render point clouds without gsplat.'
        ) from exc
    return gsplat


@torch.no_grad()
def _rasterize_recon4d_views(points: torch.Tensor, colors: torch.Tensor, gaussians: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, intrinsics: torch.Tensor, extrinsics: torch.Tensor, size: tuple[int, int], options: RenderOptions, pixel_scale: float, backgrounds: Sequence[tuple[float, float, float]] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize shared geometry with B color variants and one common occlusion depth."""
    height, width = size
    batch = colors.shape[0]
    background_colors = points.new_tensor(backgrounds if backgrounds is not None else [options.background_color] * batch, dtype=torch.float32)
    if background_colors.shape != (batch, 3):
        raise ValueError('Each rendered color variant requires one RGB background.')
    if points.shape[0] == 0:
        return background_colors[:, None, None].expand(batch, height, width, 3).clone(), points.new_full((height, width), torch.inf)
    if gaussians is not None:
        gsplat = _require_gsplat()

        quats, scales, opacities = gaussians
        images, alphas, *_, median, _ = gsplat.rasterization_2dgs(
            means=points, quats=quats, scales=scales, opacities=opacities, colors=colors,
            viewmats=extrinsics[None].expand(batch, -1, -1),
            Ks=utils3d.pt.denormalize_intrinsics(intrinsics, size)[None].expand(batch, -1, -1),
            width=width, height=height, backgrounds=background_colors,
            render_mode='RGB+D',
        )
        depth = torch.where(alphas[0, ..., 0] > 1e-3, median[0, ..., 0], torch.inf)
        return images[..., :3].float(), depth
    # Rasterize geometry once and reuse int32 point IDs for every color variant.
    rendered = utils3d.pt.rasterize_point_cloud(size, points=points.float(), point_sizes=options.point_size * pixel_scale, point_shape=options.point_shape, intrinsics=intrinsics.float(), extrinsics=extrinsics.float(), return_depth=True, return_point_id=True)
    valid = rendered['mask']
    images = background_colors[:, None, None].expand(batch, height, width, 3).clone()
    images[:, valid] = colors[:, rendered['point_id'][valid]].float()
    return images, rendered['depth']


def _camera_frustum_trail_colors(length: int, current_color: tuple[float, float, float, float], min_alpha: float) -> np.ndarray:
    """Return newest-first RGBA colors, sweeping from red to violet as the frustums age."""
    hsv = np.ones((length, 1, 3), dtype=np.float32)
    hsv[:, 0, 0] = np.linspace(0., 270., length)
    colors = np.empty((length, 4), dtype=np.float32)
    colors[:, :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0]
    colors[0, :3] = current_color[:3]
    colors[:, 3] = current_color[3] * (min_alpha + (1 - min_alpha) * (1 - np.arange(length) / length))
    return colors


def _trajectory_overlay(size: tuple[int, int], vertices: np.ndarray, colors: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray, depth: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Adapt NumPy-only demo/paper callers to GPU line rasterization."""
    if not len(vertices):
        return np.zeros((*size, 3), dtype=np.float32), np.zeros((*size, 1), dtype=np.float32)
    overlay, alpha = line_overlay(size, torch.as_tensor(vertices, device='cuda'), torch.as_tensor(colors, device='cuda'), torch.as_tensor(intrinsics, device='cuda'), torch.as_tensor(extrinsics, device='cuda'), torch.as_tensor(depth, device='cuda'), width)
    return overlay.cpu().numpy(), alpha.cpu().numpy()


@torch.no_grad()
def _predict_depth_maps(session: InferenceSession, sky_threshold: float, *, num_tokens_query: int | None = None) -> list[np.ndarray]:
    """Query each frame's depth for visualization, masking sky with infinity."""
    queries = [(frame, frame) for frame in range(session.num_frames)]
    query_kwargs = {} if num_tokens_query is None else {'num_tokens_query': num_tokens_query}
    with timeit(f'Depth estimation for visualization ({len(queries)} queries)', sync=torch.cuda.synchronize):
        maps = session.predict_maps(queries, return_depth_map=True, return_sky_mask=True, **query_kwargs)
    depths = []
    for frame in range(session.num_frames):
        result = maps.pop((frame, frame))
        depth = torch.where(result['sky_mask'] <= sky_threshold, result['depth_map'].float(), torch.inf)
        depths.append(depth.cpu().numpy())
    return depths


def _load_inference_model(*, pretrained_model_name_or_path: str | None, device_name: str, precision: str) -> MoGe4DModel:
    logger.info('Loading model...')
    if pretrained_model_name_or_path is None:
        raise click.UsageError('Provide --pretrained before the input subcommand.')
    model = MoGe4DModel.from_pretrained(pretrained_model_name_or_path).to(torch.device(device_name)).eval()
    logger.info("Model loaded (%s parameters).", f'{sum(p.numel() for p in model.parameters()):,}')
    if precision != 'fp32':
        model.enable_mixed_precision(precision, inference=True)
    return model


def _prepare_inference(
    *,
    model: MoGe4DModel,
    input_path: str,
    frame_slice: str,
    input_fps: int,
    output_fps: int,
    output_path: str,
    resize_to: int,
    num_tokens_context: int,
    pose_graph_robust: bool = False,
    pose_graph_edge_budget: int | None = None,
):
    device = model.device

    logger.info('Loading input...')
    if frame_slice:
        frame_start, frame_end, frame_skip = _parse_frame_slice(frame_slice)
    else:
        frame_start, frame_end, frame_skip = None, None, None
    input_file = Path(input_path)
    if input_file.is_file() and input_file.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
        input_images_np_u8 = [read_image(input_file, size=resize_to)]
        input_images_names = [input_file.stem]
    elif input_file.is_file():
        # Read a video file
        input_images_np_u8, video_meta = read_video(input_path, size=resize_to, start=frame_start, end=frame_end, skip=frame_skip)
        input_images_names = [f'{i:04d}' for i in range(len(input_images_np_u8))]
        if input_fps is None:
            input_fps = video_meta.get('fps', 30)
    else:
        # Read image in a folder
        input_images_np_u8, input_image_filenames = read_image_folder(input_path, size=resize_to, start=frame_start, end=frame_end, skip=frame_skip)
        input_images_names = [p.stem for p in input_image_filenames]

    input_images_np = [img.astype(np.float32) / 255 for img in input_images_np_u8]
    input_images_pt = [torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) for img in input_images_np]
    input_images_pt = to_device_dtype(input_images_pt, device=device)

    num_frames = len(input_images_pt)
    if input_fps is not None:
        input_timestamps = [i / input_fps for i in range(0, (num_frames * (frame_skip or 1)), frame_skip or 1)]
    else:
        input_timestamps = None

    share_frame_size = all(img.shape == input_images_np[0].shape for img in input_images_np)
    logger.info(
        'Loaded %s frames. Input FPS: %s. First-frame resolution: %sx%s.',
        len(input_images_np),
        input_fps if input_fps is not None else 'N/A',
        input_images_np[0].shape[1],
        input_images_np[0].shape[0],
    )

    save_name = Path(input_path.split('*')[0]).stem
    save_path = Path(output_path, save_name)
    save_path.mkdir(exist_ok=True, parents=True)

    logger.info('Encoding input frames...')
    pose_graph_options = {}
    if pose_graph_robust or pose_graph_edge_budget is not None:
        pose_graph_options = {'pose_graph_robust': pose_graph_robust, 'pose_graph_edge_budget': pose_graph_edge_budget}
    with timeit('Context encoding', sync=torch.cuda.synchronize):
        # Model layout follows the container type, so equal-size frames must be stacked to activate the dense batched encoder/decoder path; keep input_images_pt as a list for downstream per-frame rendering.
        session = model.infer(torch.stack(input_images_pt) if share_frame_size else input_images_pt, input_timestamps, num_tokens_context=num_tokens_context, **pose_graph_options)

    return {
        'device': device,
        'input_images_np': input_images_np,
        'input_images_names': input_images_names,
        'input_images_pt': input_images_pt,
        'input_images_np_u8': input_images_np_u8,
        'output_fps': output_fps,
        'save_path': save_path,
        'session': session,
        'share_frame_size': share_frame_size,
    }


def _save_input_assets(
    *,
    input_images_np_u8: list[np.ndarray],
    input_images_names: list[str],
    save_path: Path,
    output_fps: int,
    save_input_as_images: bool,
):
    save_path_images = save_path / 'input'
    save_path_images.mkdir(exist_ok=True, parents=True)
    if save_input_as_images:
        for i in range(len(input_images_np_u8)):
            write_image(save_path_images / f'{input_images_names[i]}.png', input_images_np_u8[i])
    write_video(save_path_images / 'input.mp4', input_images_np_u8, fps=output_fps, quality=8, macro_block_size=1)


@click.group(help='Inference script', chain=True)
@click.option('--output', '-o', 'output_path', default='./output', type=click.Path(), help='Output folder path')
@click.option('--output-fps', 'output_fps', type=int, default=12, show_default=True, help='FPS for saving output videos.')
@click.option('--pretrained', 'pretrained_model_name_or_path', type=str, default=None, help='Pretrained model name or path; required when loading an input.')
@click.option('--device', 'device_name', type=str, default='cuda', help='Device name (e.g. "cuda", "cuda:0"). Defaults to "cuda"')
@click.option('--precision', type=click.Choice(['fp32', 'bf16', 'fp16']), default='bf16', help='Inference autocast precision; parameter storage remains fp32. Point-map heads use fp16 in mixed-precision modes. Defaults to `bf16`.')
@click.pass_context
def cli(
    ctx: click.Context,
    output_fps: int,
    output_path: str,
    pretrained_model_name_or_path: str,
    device_name: str,
    precision: str,
):
    _setup_logging()
    ctx.ensure_object(dict)
    ctx.obj['base_params'] = {
        'output_fps': output_fps,
        'output_path': output_path,
        'pretrained_model_name_or_path': pretrained_model_name_or_path,
        'device_name': device_name,
        'precision': precision,
    }


@cli.command('input', help='Replace the current input/session; subsequent tasks use this input.')
@click.option('--path', 'input_path', type=click.Path(exists=True), required=True, help='Input video, image, or image folder.')
@click.option('--slice', '--frame-slice', 'frame_slice', type=str, default='', help='Select input frames as start:end:skip; omitted selects all frames.')
@click.option('--input-fps', type=int, default=None, help='Input FPS; defaults to video metadata when available.')
@click.option('--resize', 'resize_to', type=int, default=640, show_default=True)
@click.option('--num-tokens-context', '--nte', type=int, default=500, show_default=True)
@click.option('--save-input-as-images', is_flag=True, help='Also save input frames as images.')
@click.option('--pose-graph-robust/--no-pose-graph-robust', default=False, show_default=True, help='Use 30% harmonic-range Huber PGO.')
@click.option('--pose-graph-edge-budget', type=click.IntRange(min=1), default=None, help='Undirected edges per frame; omitted uses the session default (2).')
@click.pass_context
def input_command(ctx: click.Context, input_path: str, frame_slice: str, input_fps: int | None, resize_to: int, num_tokens_context: int, save_input_as_images: bool, pose_graph_robust: bool = False, pose_graph_edge_budget: int | None = None):
    params = ctx.obj['base_params']
    # Clear shared input state in place: Click creates all chained contexts before running them.
    for key in list(ctx.obj):
        if key not in ('base_params', 'model'):
            del ctx.obj[key]
    gc.collect()
    if 'model' not in ctx.obj:
        ctx.obj['model'] = _load_inference_model(pretrained_model_name_or_path=params['pretrained_model_name_or_path'], device_name=params['device_name'], precision=params['precision'])
    ctx.obj.update(
        _prepare_inference(
            model=ctx.obj['model'],
            input_path=input_path,
            frame_slice=frame_slice,
            input_fps=input_fps,
            output_fps=params['output_fps'],
            output_path=params['output_path'],
            resize_to=resize_to,
            num_tokens_context=num_tokens_context,
            pose_graph_robust=pose_graph_robust,
            pose_graph_edge_budget=pose_graph_edge_budget,
        )
    )
    _save_input_assets(
        input_images_np_u8=ctx.obj['input_images_np_u8'],
        input_images_names=ctx.obj['input_images_names'],
        save_path=ctx.obj['save_path'],
        output_fps=ctx.obj['output_fps'],
        save_input_as_images=save_input_as_images,
    )


def _require_input(ctx: click.Context) -> None:
    if ctx.obj is None or 'session' not in ctx.obj:
        raise click.UsageError('Run "input --path PATH" before this task.')


def _select_support_frames(ctx: click.Context, max_support_frames: int | None) -> list[int]:
    session: InferenceSession = ctx.obj['session']
    # Invalidate the session's first-selection cache when a chained task changes its limit.
    if 'support_frame_limit' not in ctx.obj or ctx.obj['support_frame_limit'] != max_support_frames:
        session.support_frame_indices = None
    indices = session.predict_support_frame_indices(max_support_frames=max_support_frames)
    ctx.obj['support_frame_limit'] = max_support_frames
    return indices


@cli.command('depth', help='Perform depth estimation task.')
@click.option('--maps', 'save_maps_', is_flag=True, help='Save raw predicted maps.')
@click.option('--maps-vis', 'save_maps_vis_', is_flag=True, help='Save colorized map visualizations.')
@click.option('--render-video', 'save_render_video_', is_flag=True, help='Save visualization videos.')
@click.option('--num-tokens-query', '--ntq', type=int, default=2500, help='Spatial token budget per query.')
@click.pass_context
def depth(
    ctx: click.Context,
    save_maps_: bool,
    save_maps_vis_: bool,
    save_render_video_: bool,
    num_tokens_query: int,
):
    _require_input(ctx)
    session: InferenceSession = ctx.obj['session']
    input_images_np: list[np.ndarray] = ctx.obj['input_images_np']
    input_images_names: list[str] = ctx.obj['input_images_names']
    save_path: Path = ctx.obj['save_path']
    output_fps: int = ctx.obj['output_fps']

    num_frames = session.num_frames
    logger.info('Performing depth estimation...')
    save_path_depth = save_path / 'depth'
    save_path_depth.mkdir(exist_ok=True, parents=True)

    queries = [(i, i) for i in range(num_frames)]
    with timeit(f'Depth estimation ({len(queries)} queries)', sync=torch.cuda.synchronize):
        results_pt = session.predict_maps(queries, num_tokens_query=num_tokens_query, return_depth_map=True)
    results_np = to_numpy(results_pt)

    if save_maps_vis_ or save_render_video_:
        depth_maps_vis = colorize_depth_maps([results_np[(i, i)]['depth_map'] for i in range(num_frames)])

    if save_maps_:
        for i in range(num_frames):
            write_depth(save_path_depth / f'{input_images_names[i]}_depth_map.png', results_np[(i, i)]['depth_map'])

    if save_maps_vis_:
        for i in range(num_frames):
            write_image(save_path_depth / f'{input_images_names[i]}_depth_map_vis.png', depth_maps_vis[i])

    if save_render_video_:
        # The video writer pads mixed-size maps for a common frame size.
        write_video(
            save_path_depth / 'depth_maps_vis.mp4',
            depth_maps_vis,
            fps=output_fps,
            quality=8,
            macro_block_size=1,
        )


def _get_tracking_maps(
    session: InferenceSession,
    queries: list[tuple[int, int]],
    *,
    num_tokens_query: int,
    return_tangent_map: bool,
    extrinsics: dict[int, torch.Tensor],
    freeze_background: bool = False,
    return_normal_map: bool = True,
) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
    """Return one coordinate-explicit map contract for the tracking renderer."""
    results = session.predict_maps(queries, num_tokens_query=num_tokens_query, return_point_map_ego=True, return_point_map_world=True, return_uncertainty_map=True, return_normal_map_ego=return_normal_map, return_normal_map_world=return_normal_map, return_dynamic_mask=True, return_tangent_map_ego=return_tangent_map, return_tangent_map_world=return_tangent_map, return_visibility_mask=True, return_sky_mask=True)

    if not freeze_background:
        return results
    for (source, target), maps in results.items():
        if source == target:
            continue
        static = maps['dynamic_mask'] < 0.1
        # Freeze static geometry at self time while preserving target-time visibility.
        self_maps = results[(source, source)]
        maps['point_map_world'] = torch.where(static[:, :, None], self_maps['point_map_world'], maps['point_map_world'])
        if return_normal_map:
            maps['normal_map_world'] = torch.where(static[:, :, None], self_maps['normal_map_world'], maps['normal_map_world'])
        if return_tangent_map:
            maps['tangent_map_world'] = torch.where(static[:, :, None, None], self_maps['tangent_map_world'], maps['tangent_map_world'])
        rotation, translation = extrinsics[target][:3, :3], extrinsics[target][:3, 3]
        stabilized_point_map_ego = self_maps['point_map_world'] @ rotation.mT + translation
        maps['point_map_ego'] = torch.where(static[:, :, None], stabilized_point_map_ego, maps['point_map_ego'])
        if return_normal_map:
            stabilized_normal_map_ego = self_maps['normal_map_world'] @ rotation.mT
            maps['normal_map_ego'] = torch.where(static[:, :, None], stabilized_normal_map_ego, maps['normal_map_ego'])
        if return_tangent_map:
            stabilized_tangent_map_ego = self_maps['tangent_map_world'] @ rotation.mT
            maps['tangent_map_ego'] = torch.where(static[:, :, None, None], stabilized_tangent_map_ego, maps['tangent_map_ego'])
        for scalar_key in ('uncertainty_map_ego', 'uncertainty_map_world', 'sky_mask'):
            if scalar_key in maps:
                maps[scalar_key] = torch.where(static, self_maps[scalar_key], maps[scalar_key])
    return results


@cli.command('recon4d', help='Perform dynamic 4D reconstruction.')
@click.option('--source', '--src', 'tracking_source_str', type=str, default='support_frames', show_default=True, help='Source frame index or comma-separated indices; "support_frames" selects them automatically using visibility coverage.')
@click.option('--max-support-frames', type=click.IntRange(min=1), default=16, show_default=True, help='Maximum automatically selected source frames; only applies to --source support_frames.')
@click.option('--num-tokens-query', type=int, default=1200, help='Spatial token budget per query.')
@click.option('--maps', 'save_maps_', is_flag=True, help='Save raw predicted maps.')
@click.option('--maps-vis', 'save_maps_vis_', is_flag=True, help='Save colorized map visualizations.')
@click.option('--render-mode', type=click.Choice(['gs', 'pcd']), default='gs', help='Visualization renderer: "pcd" for faster point rendering, "gs" for smoother Gaussian splatting (requires gsplat).')
@click.option('--ply', 'save_ply_', is_flag=True, help='Save point clouds as PLY files.')
@click.option('--save-all-views', is_flag=True, help='Also save each standalone view as an MP4. By default only overview.mp4 is written.')
@click.option('--map-video', 'save_map_video_', is_flag=True, help='Save auxiliary-map visualization videos.')
@click.option('--frame-interp', type=click.IntRange(min=1), default=2, show_default=True, help='World tracking interpolation factor for point positions and visualization camera motion.')
@click.option('--freeze-background', is_flag=True, help='Freeze static geometry at source self time; disabled by default.')
@click.option('--ground-grid/--no-ground-grid', 'render_ground_grid', default=True, show_default=True, help='Draw a dark-gray 1 m world grid at the lowest predicted point; disable for nonmetric output.')
@click.option('--confidence', 'keep_fraction', type=click.FloatRange(0, 1), default=1., show_default=True, help='Fraction of globally ranked points to retain.')
@click.option('--view-mode', 'view_mode', type=click.Choice(['bird', 'follow']), default='bird', help='World camera orbit. "bird": around the weighted scene center. "follow": depth-scaled orbit, then trajectory smoothing. Both use angle ranges and --view-period.')
@world_render_options
@click.option('--render-visibility-light/--no-render-visibility-light', default=True, show_default=True, help='Brighten visible geometry and darken invisible geometry.')
@click.option('--render-camera-trajectory/--no-render-camera-trajectory', default=True, show_default=True, help='Render fading camera frustums and an opaque yellow camera-position path. When disabled, only the current camera is shown.')
@click.option('--render-camera/--no-render-camera', default=True, show_default=True, help='Render the camera frustum.')
@click.option('--render-input-overlay/--no-render-input-overlay', default=True, show_default=True, help='Overlay the current input frame on the world-space visualization.')
@click.option('--render-wipe/--no-render-wipe', default=True, show_default=True, help='Alternate RGB and shaded geometry in overview.mp4; disabling shows RGB without hiding source previews.')
@click.option('--render-trajectory/--no-render-trajectory', default=True, show_default=True, help='Render point trajectories in both world and camera videos.')
@click.option('--trajectory-stride', type=click.IntRange(min=1), default=RenderOptions.trajectory_stride, show_default=True, help='Pixel stride for trajectories in both views.')
@click.option('--trajectory-length', type=click.IntRange(min=0), default=RenderOptions.trajectory_length, show_default=True, help='Trajectory history in original frames; zero disables trajectories in both views.')
@click.option('--trajectory-width', type=click.FloatRange(min=0, min_open=True), default=RenderOptions.trajectory_width, show_default=True, help='Trajectory width in output pixels in both views.')
@click.pass_context
def recon4d(
    ctx: click.Context,
    tracking_source_str: str,
    max_support_frames: int,
    save_maps_: bool,
    save_maps_vis_: bool,
    render_mode: str,
    save_ply_: bool,
    save_all_views: bool,
    save_map_video_: bool,
    frame_interp: int,
    freeze_background: bool,
    keep_fraction: float,
    num_tokens_query: int,
    view_mode: Literal['bird', 'follow'],
    render_visibility_light: bool,
    render_camera_trajectory: bool,
    render_camera: bool,
    render_input_overlay: bool,
    render_wipe: bool,
    render_trajectory: bool,
    azimuth_range: tuple[float, float],
    elevation_range: tuple[float, float],
    view_period: int,
    render_geometry: bool = True,
    render_ground_grid: bool = True,
    **render_kwargs,
):
    _require_input(ctx)
    render_kwargs.update(cameras=render_camera)
    try:
        options = RenderOptions(**render_kwargs)
        if not 0 <= options.motion_threshold_min < options.motion_threshold:
            raise ValueError('Expected 0 <= motion_threshold_min < motion_threshold for trajectory opacity.')
        motion = ViewMotion(azimuth_range, elevation_range, view_period)
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    tangent_edge = options.tangent_edge_atol is not None or options.tangent_edge_rtol is not None
    render_trajectory = render_trajectory and options.trajectory_length > 0

    # Filter sky pixels and point-map discontinuities, and size source Gaussians.
    SKY_THRESHOLD = 0.5

    # Color auxiliary maps and encode tracking videos.
    AUX_CMAP = 'plasma'
    AUX_VIDEO_QUALITY = 8
    VIDEO_MACRO_BLOCK_SIZE = 1

    session: InferenceSession = ctx.obj['session']
    input_images_np: list[np.ndarray] = ctx.obj['input_images_np']
    input_images_names: list[str] = ctx.obj['input_images_names']
    input_images_pt: list[torch.Tensor] = ctx.obj['input_images_pt']
    input_images_np_u8: list[np.ndarray] = ctx.obj['input_images_np_u8']
    save_path: Path = ctx.obj['save_path']
    output_fps: int = ctx.obj['output_fps']
    device: torch.device = ctx.obj['device']
    if render_ground_grid and (not session.apply_metric_scale or getattr(session.model, 'scale_head', None) is None):
        raise click.UsageError('--ground-grid requires metric scaling and a scale head. Pass --no-ground-grid to render without it.')

    if render_mode == 'gs':
        _require_gsplat()

    num_frames = session.num_frames

    if tracking_source_str == 'support_frames':
        with timeit('Support-frame selection', sync=torch.cuda.synchronize):
            track_source_indices = _select_support_frames(ctx, max_support_frames)
            logger.info('Selected support frames: %s', track_source_indices)
    else:
        track_source_indices = list(map(int, tracking_source_str.split(',')))

    logger.info('Reconstructing 4D geometry...')
    save_path_tracking = save_path / 'recon4d'
    save_path_tracking.mkdir(exist_ok=True, parents=True)

    intrinsics_pt = session.predict_camera_intrinsics()
    extrinsics_pt = session.predict_camera_extrinsics()

    fov_x, _ = utils3d.pt.intrinsics_to_fov(torch.stack([intrinsics_pt[i] for i in range(num_frames)]))
    fov_x = torch.rad2deg(fov_x)

    queries = [(source, target) for target in range(num_frames) for source in track_source_indices]
    with timeit(f'4D reconstruction ({len(queries)} queries)', sync=torch.cuda.synchronize):
        results_pt = _get_tracking_maps(session, queries, num_tokens_query=num_tokens_query, return_tangent_map=render_mode == 'gs' or tangent_edge, extrinsics=extrinsics_pt, freeze_background=freeze_background, return_normal_map=render_geometry or save_maps_ or save_maps_vis_ or save_map_video_)

    # Keep self-query edge rejection and add target-specific canonical tangent consistency.
    world_edge_masks_pt = {}
    cutoff = rank_cutoff((maps['uncertainty_map_world'] for maps in results_pt.values()), keep_fraction, largest=False)
    for source in track_source_indices:
        point_map = results_pt[(source, source)]['point_map_ego']
        valid = torch.isfinite(point_map).all(dim=-1)
        source_edge = ~valid | point_map_edge(point_map, rtol=options.edge_rtol, ltol=options.edge_ltol, kernel_size=options.edge_kernel_size, mask=valid)
        source_depth = point_map[..., 2]
        for target in range(num_frames):
            maps = results_pt[(source, target)]
            world_edge_masks_pt[(source, target)] = source_edge | point_map_tangent_edge(maps['point_map_world'], maps['tangent_map_world'], source_depth, atol=options.tangent_edge_atol if options.tangent_edge_atol is not None else 0., rtol=options.tangent_edge_rtol if options.tangent_edge_rtol is not None else 0.) if tangent_edge else source_edge
            if keep_fraction < 1:
                uncertainty = maps['uncertainty_map_world']
                world_edge_masks_pt[(source, target)] = world_edge_masks_pt[(source, target)] | ~(torch.isfinite(uncertainty) & (uncertainty <= cutoff))

    # Drop filter-only tangent maps before CPU transfer; PCD rendering uses only the resulting masks.
    if render_mode == 'pcd' and tangent_edge:
        for maps in results_pt.values():
            del maps['tangent_map_ego'], maps['tangent_map_world']
        # TODO(perf): decode and cull queries in chunks to avoid holding all PCD tangents at peak memory.

    if save_ply_ or save_maps_ or save_maps_vis_ or save_map_video_:
        with timeit('Preparing auxiliary map exports'):
            results_np = to_numpy(results_pt)

    # Visualize auxiliary maps
    if save_map_video_:
        for source in tqdm(track_source_indices, desc='Saving auxiliary-map videos'):
            write_video(
                save_path_tracking / f'{source:04d}_tracking_aux_maps_vis.mp4',
                [
                    # cv2.putText(
                        np.block([
                            [[utils3d.np.colorize_depth_map(results_np[(source, i)]['uncertainty_map_ego'])], [utils3d.np.colorize_probability_map(results_np[(source, i)]['sky_mask'], cmap=AUX_CMAP)]],
                            [[utils3d.np.colorize_probability_map(results_np[(source, i)]['dynamic_mask'], cmap=AUX_CMAP)], [utils3d.np.colorize_probability_map(results_np[(source, i)]['visibility_mask'], cmap=AUX_CMAP)]]
                        ])
                    #     f'{source} -> {i}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                    # )
                    for i in range(num_frames)
                ],
                fps=output_fps,
                quality=AUX_VIDEO_QUALITY,
                macro_block_size=VIDEO_MACRO_BLOCK_SIZE,
            )
            write_video(
                save_path_tracking / f'{source:04d}_tracking_normal_maps_vis.mp4',
                [
                    utils3d.np.colorize_normal_map(results_np[(source, i)]['normal_map_ego'], flip_yz=True)
                    for i in range(num_frames)
                ],
                fps=output_fps,
                quality=AUX_VIDEO_QUALITY,
                macro_block_size=VIDEO_MACRO_BLOCK_SIZE,
            )
            
    depth_maps = _predict_depth_maps(session, options.sky_threshold, num_tokens_query=num_tokens_query)
    world_up = np.array([0., 0., 1.])
    ground_grid = ground_grid_height(maps['point_map_world'] for maps in results_pt.values()) if render_ground_grid else None
    render_recon4d(input_images_pt=input_images_pt, save_path_tracking=save_path_tracking, output_fps=output_fps, results_pt=results_pt, intrinsics_pt=intrinsics_pt, extrinsics_pt=extrinsics_pt, world_edge_masks_pt=world_edge_masks_pt, depth_maps=depth_maps, options=options, motion=motion, view_mode=view_mode, frame_interp=frame_interp, render_mode=render_mode, render_visibility_light=render_visibility_light, render_camera_trajectory=render_camera_trajectory, render_input_overlay=render_input_overlay, render_wipe=render_wipe, render_trajectory=render_trajectory, render_geometry=render_geometry, world_up=world_up, ground_grid=ground_grid, save_all_views=save_all_views)


@torch.no_grad()
def render_recon4d(*, input_images_pt: list[torch.Tensor], save_path_tracking: Path, output_fps: int, results_pt: dict[tuple[int, int], dict[str, torch.Tensor]], intrinsics_pt: dict[int, torch.Tensor], extrinsics_pt: dict[int, torch.Tensor], world_edge_masks_pt: dict[tuple[int, int], torch.Tensor], depth_maps: list[np.ndarray], options: RenderOptions, motion: ViewMotion, view_mode: str, frame_interp: int, render_mode: str = 'pcd', render_visibility_light: bool = True, render_camera_trajectory: bool = True, render_input_overlay: bool = True, render_wipe: bool = True, render_trajectory: bool = True, render_geometry: bool = True, world_up: np.ndarray | None = None, ground_grid: float | None = None, save_all_views: bool = False) -> None:
    """Stream camera/world views and the warp summary for app and baselines."""
    num_frames = len(input_images_pt)
    device = input_images_pt[0].device
    track_source_indices = list(dict.fromkeys(source for source, _ in results_pt))
    input_images_np = [image.permute(1, 2, 0).cpu().numpy() for image in input_images_pt]
    input_images_np_u8 = [(image.clip(0, 1) * 255).round().astype(np.uint8) for image in input_images_np]
    intrinsics_np, extrinsics_np = to_numpy(intrinsics_pt), to_numpy(extrinsics_pt)
    render_trajectory = render_trajectory and options.trajectory_length > 0
    LIGHT_DIRECTION = np.array([0, -1, -1], dtype=np.float32)
    MIN_VISIBILITY_BRIGHTNESS = 0.5
    FRUSTUM_TRAIL_LENGTH, FRUSTUM_MIN_ALPHA = 15, 0.2
    if render_mode == 'gs':
        gs_scale_factors_pt = {source: results_pt[(source, source)]['point_map_ego'][..., 2:3] * .5 for source in track_source_indices}
        _require_gsplat()

    logger.info('Rendering 4D reconstruction videos...')

    camera_size = input_images_np[0].shape[:2]
    if any(frame.shape[:2] != camera_size for frame in input_images_np):
        raise click.UsageError('Camera videos require a fixed input frame size.')
    panel_height, summary_height, summary_width, panel_margin = 120, 720, 1280, 6
    body_height = summary_height - panel_height
    camera_aspect = camera_size[0] / camera_size[1]
    total_aspect = 3 * camera_aspect
    left_width = max(1, round(body_height / total_aspect))
    left_row_bounds = [0, round(body_height * camera_aspect / total_aspect), round(body_height * 2 * camera_aspect / total_aspect), body_height]
    if left_width >= summary_width:
        raise click.UsageError('Input aspect ratio leaves no room for the summary world panel.')
    inset_width = max(1, round((panel_height - 2 * panel_margin) * camera_size[1] / camera_size[0])) + 2 * panel_margin if render_input_overlay else 0
    vis_height, vis_width = options.world_height * options.ssaa, options.world_width * options.ssaa

    vis_fov = math.radians(options.fov)
    vis_intrinsics_np = utils3d.np.intrinsics_from_fov(fov_max=vis_fov, aspect_ratio=vis_width / vis_height)
    vis_intrinsics_pt = torch.tensor(vis_intrinsics_np, device=device)

    # Center and scale the world view from unfiltered self queries and original camera poses.
    self_points_world = {source: results_pt[(source, source)]['point_map_world'] for source in track_source_indices}
    center_world, scene_scale = compute_scene_center_and_scale(self_points_world, extrinsics_pt)
    if view_mode == 'follow':
        follow_scales, scene_scale = harmonic_depth_statistics(depth_maps)
    # Color camera history by age, keeping the current target red.
    frustum_palette = _camera_frustum_trail_colors(FRUSTUM_TRAIL_LENGTH, options.target_frustum_color, FRUSTUM_MIN_ALPHA)
    extrinsics_stack_np = np.stack([extrinsics_np[j] for j in range(num_frames)])
    preview_source_frustums = {}
    if options.cameras:
        for source in track_source_indices:
            vertices, edges, _ = utils3d.np.create_camera_frustum_mesh(extrinsics=extrinsics_np[source], intrinsics=intrinsics_np[source], depth=options.source_frustum_depth * scene_scale)
            center = -extrinsics_np[source][:3, 3] @ extrinsics_np[source][:3, :3]
            preview_source_frustums[source] = center + (vertices[edges] - center) * options.preview_frustum_scale

    # Color only sampled trajectories; no dense track-color surfaces are rendered.
    trajectory_points = {source: torch.stack([results_pt[(source, target)]['point_map_world'][::options.trajectory_stride, ::options.trajectory_stride] for target in range(num_frames)]) for source in (track_source_indices if render_trajectory else ())}
    tracking_color_maps = {source: colorize_trajectories_pt(list(points.unbind()), period=scene_scale * options.trajectory_color_period) for source, points in trajectory_points.items()}
    # Keep point-marker colors fixed over time, reusing trail colors when the sample grids coincide.
    track_point_colors = {
        source: tracking_color_maps[source] if source in tracking_color_maps and options.track_point_stride == options.trajectory_stride else colorize_trajectories_pt([results_pt[(source, target)]['point_map_world'][::options.track_point_stride, ::options.track_point_stride] for target in range(num_frames)], period=scene_scale * options.trajectory_color_period)
        for source in track_source_indices
    }
    trajectory_valid_masks = {
        source: torch.stack([
            (results_pt[(source, target)]['sky_mask'][::options.trajectory_stride, ::options.trajectory_stride] <= options.sky_threshold)
            & ~world_edge_masks_pt[(source, target)][::options.trajectory_stride, ::options.trajectory_stride]
            & torch.isfinite(trajectory_points[source][target]).all(dim=-1)
            for target in range(num_frames)
        ])
        for source in trajectory_points
    }
    world_camera_centers_np = -np.einsum('tji,tj->ti', extrinsics_stack_np[:, :3, :3], extrinsics_stack_np[:, :3, 3])
    world_camera_centers = torch.as_tensor(world_camera_centers_np, device=device)

    # Share valid camera depths between the depth background, trail occlusion and color range.
    depth_valid = [np.isfinite(depth) & (depth > 0) for depth in depth_maps]
    depth_ranges = [(float(depth[valid].min()), float(depth[valid].max())) for depth, valid in zip(depth_maps, depth_valid) if valid.any()]
    if not depth_ranges:
        logger.warning('No valid non-sky depth values; depth visualization will be black.')
    depth_near, depth_far = (min(bounds[0] for bounds in depth_ranges), max(bounds[1] for bounds in depth_ranges)) if depth_ranges else (1., 2.)
    depth_far = max(depth_far, depth_near * 1.001)

    if view_mode == 'follow':
        follow_poses = follow_camera_trajectory(extrinsics_stack_np, follow_scales, options, motion, frame_interp, world_up)
    else:
        extrinsics_anchor_np = _mean_camera_extrinsics(extrinsics_stack_np)
    center_world_np = center_world.detach().cpu().numpy()

    # Precompute the query panel renderer once (caches resized thumbnails
    # and the filmstrip background; each draw only takes frame indices).
    query_panel_drawer = VideoQueryPanel(
        (panel_height, summary_width - inset_width),
        all_frames=input_images_np_u8,
        num_frames=num_frames,
        margin=panel_margin,
        background_color=PANEL_BACKGROUND_COLOR,
    )

    # Stream independent views and the warp summary without full-clip render caches.
    with ExitStack() as streams:
        camera_names = ('rgb_trajs', 'depth_trajs', 'rgb_track_points')
        surface_names = ('world_rgb_trajs', 'world_geom_trajs') if render_geometry else ('world_rgb_trajs',)
        surface_backgrounds = (options.background_color, options.geom_background_color) if render_geometry else (options.background_color,)
        output_names = (*camera_names, *surface_names, 'overview') if save_all_views else ('overview',)
        writers = {name: streams.enter_context(video_writer(save_path_tracking / f'{name}.mp4', output_fps if name in camera_names else output_fps * frame_interp)) for name in output_names}
        rendered_frame_count = (num_frames - 1) * frame_interp + 1
        if render_geometry:
            light_dir_pt = torch.from_numpy(np.ascontiguousarray(LIGHT_DIRECTION @ extrinsics_np[0][:3, :3])).to(device=device)

        def render_world_queries(frame_time: float, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
            points, quats, scales, rgb_colors, shading_colors, opacities = [], [], [], [], [], []
            previews = []
            if render_geometry:
                camera_center = -camera[:3, 3] @ camera[:3, :3]
            left = int(math.floor(frame_time))
            fraction = frame_time - left
            nearest = int(math.floor(frame_time + .5))
            preview_grid = project_ground_grid((120, 160), ground_grid, vis_intrinsics_pt, camera, scene_scale, 1.) if not fraction and ground_grid is not None else None
            for source in track_source_indices:
                maps = results_pt[(source, nearest)]
                point_map = results_pt[(source, left)]['point_map_world']
                if fraction:
                    point_map = torch.lerp(point_map, results_pt[(source, left + 1)]['point_map_world'], fraction)
                mask = (maps['sky_mask'] <= options.sky_threshold) & ~world_edge_masks_pt[(source, nearest)]
                color = input_images_pt[source].permute(1, 2, 0)
                if render_geometry:
                    shading = simple_shading_torch(normal_dir=maps['normal_map_world'], light_dir=light_dir_pt, view_dir=camera_center - point_map).float()
                if render_visibility_light:
                    brightness = MIN_VISIBILITY_BRIGHTNESS + (1 - MIN_VISIBILITY_BRIGHTNESS) * maps['visibility_mask'][..., None]
                    color = color * brightness
                    if render_geometry:
                        shading = shading * brightness
                points.append(point_map[mask])
                rgb_colors.append(color[mask])
                if render_geometry:
                    shading_colors.append(shading[mask])
                source_gaussians = None
                if render_mode == 'gs':
                    tangent = maps['tangent_map_world'][mask]
                    quat, scale = tangent_to_2dgs(tangent[:, 1] / point_map.shape[0], tangent[:, 0] / point_map.shape[1])
                    quats.append(quat)
                    scales.append(scale * gs_scale_factors_pt[source][mask])
                    opacities.append(torch.ones(len(tangent), device=device))
                    source_gaussians = quats[-1], scales[-1], opacities[-1]
                # Render preview tiles only at input timestamps; subframes reuse the last labeled strip.
                if fraction:
                    continue
                preview, preview_depth = _rasterize_recon4d_views(points[-1], rgb_colors[-1][None], source_gaussians, vis_intrinsics_pt, camera, (120, 160), options, 160 / options.world_width)
                if preview_grid is not None:
                    preview[0] = blend_ground_grid(preview[0], preview_depth, preview_grid)
                if options.cameras:
                    segments, attributes = preview_camera_geometry[source]
                    overlay, alpha = line_overlay((120, 160), segments, attributes, vis_intrinsics_pt, camera, preview_depth, options.frustum_line_width)
                    preview[0] = overlay * alpha + preview[0] * (1 - alpha)
                previews.append((preview[0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy())
            if not points:
                return camera.new_tensor(surface_backgrounds)[:, None, None].expand(len(surface_names), vis_height, vis_width, 3).clone(), camera.new_full((vis_height, vis_width), torch.inf), previews
            colors = torch.stack((torch.cat(rgb_colors), torch.cat(shading_colors))) if render_geometry else torch.cat(rgb_colors)[None]
            gaussians = (torch.cat(quats), torch.cat(scales), torch.cat(opacities)) if render_mode == 'gs' else None
            images, depth = _rasterize_recon4d_views(torch.cat(points), colors, gaussians, vis_intrinsics_pt, camera, (vis_height, vis_width), options, options.ssaa, backgrounds=surface_backgrounds)
            return images, depth, previews

        def output_image(image: torch.Tensor) -> np.ndarray:
            if options.ssaa > 1:
                image = torch.nn.functional.interpolate(image.permute(2, 0, 1)[None], size=(options.world_height, options.world_width), mode='area')[0].permute(1, 2, 0)
            return (image.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()

        for i in trange(num_frames, desc='Rendering 4D reconstruction'):
            vertices, attributes = trajectory_segments(trajectory_points, trajectory_valid_masks, tracking_color_maps, world_camera_centers, float(i), options)
            depth = torch.as_tensor(np.where(depth_valid[i], depth_maps[i], np.inf).astype(np.float32), device=device)
            input_image = input_images_pt[i].permute(1, 2, 0).float()
            depth_image = torch.as_tensor(utils3d.np.colorize_depth_map(depth_maps[i], mask=depth_valid[i], near=depth_near, far=depth_far), device=device).float() / 255.
            rgb, depth_image = camera_trajectory_overlay(torch.stack((input_image, depth_image)), vertices, attributes, intrinsics_pt[i], extrinsics_pt[i], depth, options.trajectory_width).unbind()
            # Keep off-image tracks for the wider overlay; apply in-image visibility in the shared renderer.
            marker_points, marker_colors, marker_visibility = [], [], []
            stride = options.track_point_stride
            for source in track_source_indices:
                maps = results_pt[(source, i)]
                points = maps['point_map_world'][::stride, ::stride]
                valid = (maps['sky_mask'][::stride, ::stride] <= options.sky_threshold) & ~world_edge_masks_pt[(source, i)][::stride, ::stride] & torch.isfinite(points).all(-1)
                marker_points.append(points[valid])
                marker_colors.append(track_point_colors[source][valid])
                marker_visibility.append(maps['visibility_mask'][::stride, ::stride][valid])
            marker_points, marker_colors = torch.cat(marker_points), torch.cat(marker_colors)
            marker_image = tracking_point_overlay(input_image, marker_points, marker_colors, intrinsics_pt[i], extrinsics_pt[i], options.track_point_size, visibility=torch.cat(marker_visibility))
            camera_current = {name: (image.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy() for name, image in (('rgb_trajs', rgb), ('depth_trajs', depth_image), ('rgb_track_points', marker_image))}
            if save_all_views:
                for name, image in camera_current.items():
                    writers[name](image)

            # Prepare integer-time summary panels and camera geometry once for this group of subframes.
            canvas_base = np.empty((summary_height, summary_width, 3), dtype=np.uint8)
            canvas_base[:] = PANEL_BACKGROUND_COLOR
            for slot, name in enumerate(camera_names):
                top, bottom = panel_height + left_row_bounds[slot], panel_height + left_row_bounds[slot + 1]
                canvas_base[top:bottom, :left_width] = cv2.resize(camera_current[name], (left_width, bottom - top), interpolation=cv2.INTER_AREA)
            right_size = (body_height, summary_width - left_width)
            if render_input_overlay:
                cur_frame = input_images_np_u8[i]
                fh, fw = cur_frame.shape[:2]
                inset_max_w = inset_width - 2 * panel_margin
                inset_max_h = panel_height - 2 * panel_margin
                scale = min(inset_max_w / fw, inset_max_h / fh)
                inset_w = max(1, round(fw * scale))
                inset_h = max(1, round(fh * scale))
                cur_frame_resized = cv2.resize(cur_frame, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
                ix0 = panel_margin + (inset_max_w - inset_w) // 2
                iy0 = panel_margin + (inset_max_h - inset_h) // 2
                canvas_base[iy0:iy0 + inset_h, ix0:ix0 + inset_w] = cur_frame_resized
                draw_image_border(canvas_base[:panel_height, :inset_width], (iy0, ix0, inset_h, inset_w))

            if options.cameras:
                frustum_segments, frustum_colors = [], []
                first_frustum = max(0, i - FRUSTUM_TRAIL_LENGTH + 1) if render_camera_trajectory else i
                for j in range(first_frustum, i + 1):
                    frustum_depth = options.target_frustum_depth if j == i else options.source_frustum_depth
                    camera_vertices, camera_edges, _ = utils3d.np.create_camera_frustum_mesh(extrinsics=extrinsics_np[j], intrinsics=intrinsics_np[j], depth=frustum_depth * scene_scale)
                    color = frustum_palette[i - j]
                    frustum_segments.append(camera_vertices[camera_edges])
                    frustum_colors.append(np.broadcast_to(color, (len(camera_edges), 4)))
                if render_camera_trajectory and i > 0:
                    camera_segments = np.stack((world_camera_centers_np[:i], world_camera_centers_np[1:i + 1]), axis=1)
                    frustum_segments.append(camera_segments)
                    frustum_colors.append(np.broadcast_to(np.array([1., 1., 0., 1.], dtype=np.float32), (len(camera_segments), 4)))
                frustum_segments = torch.as_tensor(np.concatenate(frustum_segments, axis=0), device=device, dtype=torch.float32)
                frustum_colors = torch.as_tensor(np.concatenate(frustum_colors, axis=0), device=device, dtype=torch.float32)
                # Cache only each query's source and current target frames, drawing the target last.
                target_vertices, target_edges, _ = utils3d.np.create_camera_frustum_mesh(extrinsics=extrinsics_np[i], intrinsics=intrinsics_np[i], depth=options.target_frustum_depth * scene_scale * options.preview_frustum_scale)
                target_segments = target_vertices[target_edges]
                preview_camera_geometry = {
                    source: (
                        torch.as_tensor(np.concatenate((source_segments, target_segments)), device=device, dtype=torch.float32),
                        torch.as_tensor(np.concatenate((np.broadcast_to(options.source_frustum_color, (len(source_segments), 4)), np.broadcast_to(options.target_frustum_color, (len(target_segments), 4)))), device=device, dtype=torch.float32),
                    )
                    for source, source_segments in preview_source_frustums.items()
                }

            # Group output times by nearest integer frame; half-frame ties belong to the later frame.
            first_render = max(0, i * frame_interp - frame_interp // 2)
            last_render = min(rendered_frame_count, (i + 1) * frame_interp - frame_interp // 2)
            for render_index in range(first_render, last_render):
                frame_left, subframe = divmod(render_index, frame_interp)
                fraction = subframe / frame_interp
                frame_time = frame_left + fraction
                vis_extrinsics_np = follow_poses[render_index] if view_mode == 'follow' else animated_camera_extrinsics(center_world_np, scene_scale, extrinsics_anchor_np, options, motion, frame_time, 'bird')
                vis_extrinsics_pt = torch.from_numpy(vis_extrinsics_np).to(device=device)

                world_images, render_world_depth, source_previews = render_world_queries(frame_time, vis_extrinsics_pt)
                if ground_grid is not None:
                    world_images = overlay_ground_grid(world_images, ground_grid, vis_intrinsics_pt, vis_extrinsics_pt, render_world_depth, scene_scale, options.ssaa)

                trajs_vertices, trajs_colors = trajectory_segments(trajectory_points, trajectory_valid_masks, tracking_color_maps, world_camera_centers, frame_time, options)
                render_world_trajs_overlay_image, alpha = line_overlay((vis_height, vis_width), trajs_vertices, trajs_colors, vis_intrinsics_pt, vis_extrinsics_pt, render_world_depth, options.trajectory_width * options.ssaa)
                world_images = render_world_trajs_overlay_image[None] * alpha[None] + world_images * (1 - alpha[None])

                if options.cameras:
                    render_world_camera_frustum_overlay_image, alpha = line_overlay((vis_height, vis_width), frustum_segments, frustum_colors, vis_intrinsics_pt, vis_extrinsics_pt, render_world_depth, options.frustum_line_width * options.ssaa)
                    world_images = render_world_camera_frustum_overlay_image[None] * alpha[None] + world_images * (1 - alpha[None])
                world_current = {}
                for name, image in zip(surface_names, world_images):
                    image_u8 = output_image(image)
                    if save_all_views:
                        writers[name](image_u8)
                    world_current[name] = image_u8

                canvas = canvas_base.copy()

                # The isolated-source previews only overlay the warp summary, never the independent videos.
                canvas[:panel_height, inset_width:] = query_panel_drawer.draw(queries=[(source, frame_time) for source in track_source_indices])
                viewport = canvas[panel_height:, left_width:]
                viewport[:] = crop_to_fill(world_current['world_rgb_trajs'], right_size)
                if render_wipe and render_geometry:
                    geometry_mask = diagonal_region_map(right_size, frame_time / output_fps) % 2
                    cv2.copyTo(crop_to_fill(world_current['world_geom_trajs'], right_size), geometry_mask, viewport)
                if subframe == 0:
                    preview_strip = compose_source_preview_strip(source_previews, track_source_indices, frame_left, right_size[1])
                strip_h, strip_w = preview_strip.shape[:2]
                canvas[panel_height:panel_height + strip_h, left_width:left_width + strip_w] = preview_strip
                writers['overview'](canvas)
    logger.info('Saved %d reconstruction video(s) to %s', len(output_names), save_path_tracking)


@cli.command('recon3d', help='Perform 3D reconstruction at self time or a selected target time.')
@click.option('--source', 'recon_source_str', type=str, default='all_frames', help='Specify the source frame indices for reconstruction, e.g., "0,5,10" or "support_frames" for automatic visibility-based selection.')
@click.option('--max-support-frames', type=click.IntRange(min=1), default=None, help='Maximum automatically selected source frames; only applies to --source support_frames. Omitted means no limit.')
@click.option('--target', 'recon_target', type=int, default=None, help='Target frame for reconstruction; omitted queries each source at its own time. Point maps and PLY files use world coordinates.')
@click.option('--render-mode', type=click.Choice(['gs', 'pcd']), default='pcd', help='Visualization renderer: "pcd" for faster point rendering, "gs" for smoother Gaussian splatting (requires gsplat).')
@click.option('--ply', 'save_ply_', is_flag=True, help='Save per-source point clouds as PLY files.')
@click.option('--sample-point', type=click.Choice(['pixel', 'voxel']), default='voxel', show_default=True, help='Point sampling for rendering and filtered PLY exports. Maps and the full PLY remain unchanged.')
@click.option('--pixel-downsample', type=click.IntRange(min=1), default=2, show_default=True, help='Pixel-mode stride along H/W; 1 keeps every pixel. Ignored in voxel mode.')
@click.option('--voxel-num-samples', type=click.IntRange(min=1), default=3000000, show_default=True, help='Target voxel count per output cloud after filtering and merging sources. Voxel observations are averaged; GS retains full 3D covariance. Per-source PLYs are fused independently.')
@click.option('--maps', 'save_maps_', is_flag=True, help='Save predicted point, uncertainty, normal, dynamic and visibility maps.')
@click.option('--render-video', 'save_render_video_', is_flag=True, help='Save a 1280x720 composite with RGB/timeline, bird, depth and follow views.')
@click.option('--remove-dynamic', is_flag=True, help='Remove points whose dynamic-mask probability is at least 0.1 from rendering and PLY exports.')
@click.option('--ground-grid/--no-ground-grid', 'render_ground_grid', default=True, show_default=True, help='Draw a dark-gray 1 m world grid at the lowest predicted point; disable for nonmetric output.')
@click.option('--render-camera/--no-render-camera', 'cameras', default=True, show_default=True, help='Render source frustums in green, the target camera in red, and a yellow path connecting displayed camera centers.')
@click.option('--confidence', 'keep_fraction', type=click.FloatRange(0, 1), default=1., show_default=True, help='Fraction of globally ranked points to retain.')
@reconstruction_render_options
@click.pass_context
def recon3d(
    ctx: click.Context,
    recon_source_str: str,
    max_support_frames: int | None,
    recon_target: int | None,
    render_mode: str,
    save_ply_: bool,
    sample_point: str,
    pixel_downsample: int,
    voxel_num_samples: int,
    save_maps_: bool,
    save_render_video_: bool,
    remove_dynamic: bool,
    keep_fraction: float,
    azimuth_range: tuple[float, float],
    elevation_range: tuple[float, float],
    view_period: int,
    render_ground_grid: bool = True,
    **render_kwargs,
):
    _require_input(ctx)
    try:
        options = ReconstructionRenderOptions(**render_kwargs)
        motion = ViewMotion(azimuth_range, elevation_range, view_period)
    except ValueError as error:
        raise click.UsageError(str(error)) from error

    session: InferenceSession = ctx.obj['session']
    if save_render_video_ and render_ground_grid and (not session.apply_metric_scale or getattr(session.model, 'scale_head', None) is None):
        raise click.UsageError('--ground-grid requires metric scaling and a scale head. Pass --no-ground-grid to render without it.')
    input_images_np: list[np.ndarray] = ctx.obj['input_images_np']
    input_images_pt: list[torch.Tensor] = ctx.obj['input_images_pt']
    input_images_names: list[str] = ctx.obj['input_images_names']
    input_images_np_u8: list[np.ndarray] = ctx.obj['input_images_np_u8']
    save_path: Path = ctx.obj['save_path']
    output_fps: int = ctx.obj['output_fps']
    device: torch.device = ctx.obj['device']

    num_frames = session.num_frames
    if recon_target is not None and (recon_target < 0 or recon_target >= num_frames):
        raise click.BadParameter(f'Target index must be in [0, {num_frames - 1}].', param_hint='--target')

    if recon_source_str == 'support_frames':
        with timeit('Support-frame selection', sync=torch.cuda.synchronize):
            recon_source_indices = _select_support_frames(ctx, max_support_frames)
            logger.info('Selected support frames: %s', recon_source_indices)
    elif recon_source_str == 'all_frames':
        recon_source_indices = list(range(num_frames))
    else:
        recon_source_indices = [int(s.strip()) for s in recon_source_str.split(',') if s.strip()]

    if len(recon_source_indices) == 0:
        raise click.BadParameter('No valid source indices provided.', param_hint='--source')

    if any(s < 0 or s >= num_frames for s in recon_source_indices):
        raise click.BadParameter(f'Source indices must be in [0, {num_frames - 1}].', param_hint='--source')

    save_path_recon = save_path / 'reconstruction'
    save_path_recon.mkdir(exist_ok=True, parents=True)

    need_gs = render_mode == 'gs' and save_render_video_
    if need_gs:
        _require_gsplat()
    need_maps = save_maps_ or save_ply_ or save_render_video_
    pixel_sample = (slice(None, None, pixel_downsample if sample_point == 'pixel' else 1),) * 2

    logger.info('Reconstructing 3D geometry...')
    recon_maps_pt: dict[int, dict] = {}
    self_points_world: dict[int, torch.Tensor] = {}
    gs_depths_pt: dict[int, torch.Tensor] = {}

    def _prepare_render_geometry(self_camera_points: dict[int, torch.Tensor]) -> tuple[dict[int, torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        edge_masks, gs_maps = {}, {}
        for source, points in self_camera_points.items():
            # Derive source-pixel culling and metric Gaussian scales before leaving the query path.
            valid = torch.isfinite(points).all(dim=-1)
            edge_masks[source] = ~valid | point_map_edge(points, rtol=options.edge_rtol, ltol=options.edge_ltol, kernel_size=options.edge_kernel_size, mask=valid)
            if need_gs and sample_point == 'voxel':
                gs_depths_pt[source] = points[..., 2]
            elif need_gs:
                tangent_map = recon_maps_pt[source]['tangent_map']
                # Sample Gaussians before conversion, retaining the original per-pixel footprint.
                height, width = tangent_map.shape[:2]
                tangent_map = tangent_map[pixel_sample]
                quats, scales = tangent_to_2dgs(tangent_map[:, :, 1] / height, tangent_map[:, :, 0] / width)
                gs_maps[source] = (quats, scales * (points[pixel_sample][..., 2:3] * 0.5))
        return edge_masks, gs_maps

    queries = [(source, source if recon_target is None else recon_target) for source in recon_source_indices]
    # Add self geometry only for scene framing, source edge filtering and Gaussian scale.
    if save_render_video_ and recon_target is not None:
        queries += [(source, source) for source in recon_source_indices if source != recon_target]
    with timeit(f'3D reconstruction ({len(queries)} queries)', sync=torch.cuda.synchronize):
        results_pt = session.predict_maps(queries, return_point_map_world=True, return_point_map_ego=save_render_video_, return_tangent_map_world=need_gs, return_normal_map_world=save_maps_, return_uncertainty_map=need_maps, return_dynamic_mask=save_maps_ or remove_dynamic, return_visibility_mask=save_maps_, return_sky_mask=need_maps)

    # Adapt output names without transforming or blending the session's world maps.
    for source in recon_source_indices:
        maps = results_pt[(source, source if recon_target is None else recon_target)]
        recon_maps_pt[source] = {key: maps[f'{key}_world'] for key in ('point_map', 'normal_map', 'tangent_map', 'uncertainty_map') if f'{key}_world' in maps}
        recon_maps_pt[source].update({key: maps[key] for key in ('sky_mask', 'dynamic_mask', 'visibility_mask') if key in maps})
    if save_render_video_:
        self_points_world = {source: results_pt[(source, source)]['point_map_world'] for source in recon_source_indices}
        extrinsics_pt = session.predict_camera_extrinsics()
        edge_masks_pt, gs_maps_pt = _prepare_render_geometry({source: results_pt[(source, source)]['point_map_ego'] for source in recon_source_indices})

    # Export and render only world geometry and prepared source-pixel masks below this boundary.
    if need_maps:
        cutoff = rank_cutoff((maps['uncertainty_map'] for maps in recon_maps_pt.values()), keep_fraction, largest=False)
    recon_maps_np = to_numpy(recon_maps_pt)

    # Tag used in output file/dir names to distinguish self-time vs target-time recon.
    target_tag = 'self' if recon_target is None else f'target{recon_target:04d}'

    if save_maps_:
        logger.info('Saving reconstruction maps...')
        save_path_maps = save_path_recon / target_tag
        save_path_maps.mkdir(exist_ok=True, parents=True)
        for source in recon_source_indices:
            result = recon_maps_np[source]
            write_point_map(save_path_maps / f'{input_images_names[source]}_point_map.exr', result['point_map'], precision='float')
            if 'uncertainty_map' in result:
                np.save(save_path_maps / f'{input_images_names[source]}_uncertainty_map.npy', result['uncertainty_map'])
            if 'normal_map' in result:
                write_normal_map(save_path_maps / f'{input_images_names[source]}_normal_map.png', result['normal_map'], flip_yz=True)
            if 'dynamic_mask' in result:
                write_probability_map(save_path_maps / f'{input_images_names[source]}_dynamic_mask.png', result['dynamic_mask'])
            if 'visibility_mask' in result:
                write_probability_map(save_path_maps / f'{input_images_names[source]}_visibility_mask.png', result['visibility_mask'])

    if save_ply_:
        logger.info('Saving per-source point clouds...')
        merged_points, merged_colors = [], []
        for source in recon_source_indices:
            result = recon_maps_np[source]
            point_map = result['point_map'][pixel_sample]
            mask = np.isfinite(point_map).all(axis=-1)
            if 'sky_mask' in result:
                mask &= result['sky_mask'][pixel_sample] < 0.5
            if keep_fraction < 1:
                uncertainty = result['uncertainty_map'][pixel_sample]
                mask &= np.isfinite(uncertainty) & (uncertainty <= cutoff)
            if remove_dynamic:
                mask &= result['dynamic_mask'][pixel_sample] < 0.1
            points = point_map[mask]
            colors = input_images_np[source][pixel_sample][mask] * 255 if sample_point == 'voxel' else input_images_np_u8[source][pixel_sample][mask]
            # Retain unsampled candidates so the merged cloud gets one global voxel budget.
            merged_points.append(points)
            merged_colors.append(colors)
            if sample_point == 'voxel':
                points, colors = voxel_reduce_numpy(points, colors, voxel_num_samples)
                colors = colors.round().clip(0, 255).astype(np.uint8)
            save_ply(
                save_path_recon / f'recon_source{source:04d}_{target_tag}.ply',
                points,
                faces=None,
                vertex_colors=colors,
            )

        logger.info('Saving merged point cloud...')
        merged_points = np.concatenate(merged_points, axis=0) if merged_points else np.zeros((0, 3), dtype=np.float32)
        merged_colors = np.concatenate(merged_colors, axis=0) if merged_colors else np.zeros((0, 3), dtype=np.uint8)
        if sample_point == 'voxel':
            merged_points, merged_colors = voxel_reduce_numpy(merged_points, merged_colors, voxel_num_samples)
            merged_colors = merged_colors.round().clip(0, 255).astype(np.uint8)
        save_ply(
            save_path_recon / f'recon_merged_{target_tag}.ply',
            merged_points,
            faces=None,
            vertex_colors=merged_colors,
        )
        logger.info('Merged point cloud: %d points', len(merged_points))

        logger.info('Saving unfiltered point cloud...')
        full_points = []
        full_colors = []
        for source in recon_source_indices:
            point_map = recon_maps_np[source]['point_map']
            # Keep every finite pixel without sky, uncertainty or downsample filtering, while honoring explicit dynamic removal.
            mask = np.isfinite(point_map).all(axis=-1)
            if remove_dynamic:
                mask &= recon_maps_np[source]['dynamic_mask'] < 0.1
            full_points.append(point_map[mask])
            full_colors.append(input_images_np_u8[source][mask])
        full_points = np.concatenate(full_points, axis=0) if full_points else np.zeros((0, 3), dtype=np.float32)
        full_colors = np.concatenate(full_colors, axis=0) if full_colors else np.zeros((0, 3), dtype=np.uint8)
        save_ply(
            save_path_recon / f'recon_full_{target_tag}.ply',
            full_points,
            faces=None,
            vertex_colors=full_colors,
        )
        logger.info('Unfiltered point cloud: %d points', len(full_points))

    if save_render_video_:
        logger.info('Rendering 3D reconstruction video...')
        ground_grid = ground_grid_height(maps['point_map'] for maps in recon_maps_pt.values()) if render_ground_grid else None
        if render_mode == 'gs':
            points, quats, scales, colors = [], [], [], []
            tangents = []
            for source in recon_source_indices:
                result = recon_maps_pt[source]
                point_map_pt = result['point_map'][pixel_sample]  # already world space
                color_map_pt = input_images_pt[source].permute(1, 2, 0)[pixel_sample]

                mask = torch.isfinite(point_map_pt).all(dim=-1) & ~edge_masks_pt[source][pixel_sample]
                if 'sky_mask' in result:
                    mask &= result['sky_mask'][pixel_sample] <= options.sky_threshold
                if keep_fraction < 1:
                    uncertainty = result['uncertainty_map'][pixel_sample]
                    mask &= torch.isfinite(uncertainty) & (uncertainty <= cutoff)
                if remove_dynamic:
                    mask &= result['dynamic_mask'][pixel_sample] < 0.1

                if mask.any():
                    points.append(point_map_pt[mask])
                    if sample_point == 'voxel':
                        # Form metric world axes only for valid pixels; fuse before converting to rotations/scales.
                        height, width = result['tangent_map'].shape[:2]
                        axes = result['tangent_map'][mask]
                        footprint = gs_depths_pt[source][mask] * .5
                        tangents.append(axes * (footprint[:, None] / axes.new_tensor([width, height]))[:, :, None])
                    else:
                        gs_quat_map_pt, gs_scale_map_pt = gs_maps_pt[source]
                        quats.append(gs_quat_map_pt[mask])
                        scales.append(gs_scale_map_pt[mask])
                    colors.append(color_map_pt[mask])

            if len(points) > 0:
                points = torch.cat(points, dim=0)
                colors = torch.cat(colors, dim=0)
                if sample_point == 'voxel':
                    tangents = torch.cat(tangents, dim=0)
                else:
                    quats = torch.cat(quats, dim=0)
                    scales = torch.cat(scales, dim=0)
            else:
                points = torch.zeros((0, 3), device=device)
                quats = torch.zeros((0, 4), device=device)
                scales = torch.zeros((0, 3), device=device)
                colors = torch.zeros((0, 3), device=device)
                tangents = torch.zeros((0, 2, 3), device=device)

        elif render_mode == 'pcd':
            points, colors = [], []
            edge_masks_np = to_numpy(edge_masks_pt)
            for source in recon_source_indices:
                result = recon_maps_np[source]
                point_map = result['point_map'][pixel_sample]  # already world space
                mask = np.isfinite(point_map).all(axis=-1) & ~edge_masks_np[source][pixel_sample]
                if 'sky_mask' in result:
                    mask &= result['sky_mask'][pixel_sample] <= options.sky_threshold
                if keep_fraction < 1:
                    uncertainty = result['uncertainty_map'][pixel_sample]
                    mask &= np.isfinite(uncertainty) & (uncertainty <= cutoff)
                if remove_dynamic:
                    mask &= result['dynamic_mask'][pixel_sample] < 0.1
                if mask.any():
                    points.append(point_map[mask])
                    colors.append(input_images_np[source][pixel_sample][mask].astype(np.float32))

            if len(points) > 0:
                points = np.concatenate(points, axis=0)
                colors = np.concatenate(colors, axis=0)
            else:
                points = np.zeros((0, 3), dtype=np.float32)
                colors = np.zeros((0, 3), dtype=np.float32)

        if render_mode == 'pcd':
            points, colors = torch.from_numpy(points), torch.from_numpy(colors)
        gaussians = (quats, scales, points.new_ones(len(points))) if need_gs and sample_point == 'pixel' else None
        if sample_point == 'voxel':
            if need_gs:
                points, colors, covariance = voxel_reduce(points, colors, voxel_num_samples, tangents=tangents)
                assert covariance is not None
                gaussians = GaussianCovariances(covariance, points.new_ones(len(points)))
            else:
                points, colors, _ = voxel_reduce(points, colors, voxel_num_samples)
        recon_vis = render_recon3d(
            points, colors, gaussians=gaussians,
            self_points_world=self_points_world, intrinsics=session.predict_camera_intrinsics() if options.cameras else None,
            extrinsics=extrinsics_pt, target=recon_target, options=options, motion=motion,
            input_images=input_images_np_u8, depth_maps=_predict_depth_maps(session, options.sky_threshold),
            world_up=np.array([0., 0., 1.]),
            ground_grid=ground_grid,
        )
        with video_writer(save_path_recon / f'{target_tag}.mp4', output_fps) as append_frame:
            for image in recon_vis:
                append_frame(image)


if __name__ == '__main__':
    cli()
