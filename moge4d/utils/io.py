import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import zipfile
import json
import io
from contextlib import contextmanager
from typing import *
from numbers import Number
from pathlib import Path
import re
from PIL import Image, PngImagePlugin

import numpy as np
import cv2 
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d

from .toolbox import filter_dict


def save_glb(
    save_path: Union[str, os.PathLike], 
    vertices: np.ndarray, 
    faces: np.ndarray, 
    vertex_uvs: np.ndarray,
    texture: np.ndarray,
    vertex_normals: np.ndarray = None,
):
    import trimesh
    import trimesh.visual
    from PIL import Image

    trimesh.Trimesh(
        vertices=vertices, 
        faces=faces, 
        vertex_normals=vertex_normals,
        visual = trimesh.visual.texture.TextureVisuals(
            uv=vertex_uvs, 
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(texture),
                metallicFactor=0.5,
                roughnessFactor=1.0
            )
        ),
        process=False
    ).export(save_path)


def save_ply(
    save_path: Union[str, os.PathLike], 
    vertices: np.ndarray, 
    faces: np.ndarray | None = None,
    vertex_colors: np.ndarray | None = None, 
    vertex_normals: np.ndarray | None = None,
):
    data = {
        'vertex': {
            'x': vertices[:, 0],
            'y': vertices[:, 1],
            'z': vertices[:, 2],
        }
    }
    if vertex_colors is not None:
        data['vertex']['red'] = vertex_colors[:, 0]
        data['vertex']['green'] = vertex_colors[:, 1]
        data['vertex']['blue'] = vertex_colors[:, 2]
    if vertex_normals is not None:
        data['vertex']['nx'] = vertex_normals[:, 0]
        data['vertex']['ny'] = vertex_normals[:, 1]
        data['vertex']['nz'] = vertex_normals[:, 2]
    if faces is not None:
        data['face'] = {
            'vertex_indices': faces
        }

    utils3d.np.write_ply(save_path, data=data)


def save_gaussian_splat_ply(
    save_path: Union[str, os.PathLike], 
    positions: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    colors: np.ndarray,
    opacity: np.ndarray | None = None,
):
    positions = np.asarray(positions)
    scales = np.asarray(scales)
    rotations = np.asarray(rotations)
    colors = np.asarray(colors)

    assert positions.ndim == 2 and positions.shape[1] == 3, f"positions must be (N, 3), got {positions.shape}"
    assert scales.ndim == 2 and scales.shape[1] == 3, f"scales must be (N, 3), got {scales.shape}"
    assert rotations.ndim == 2 and rotations.shape[1] == 4, f"rotations must be (N, 4), got {rotations.shape}"
    assert colors.ndim == 2 and colors.shape[1] in (3, 4), f"colors must be (N, 3) or (N, 4), got {colors.shape}"

    num_points = positions.shape[0]
    rgb = colors.astype(np.float32, copy=False)
    if rgb.size > 0 and (np.issubdtype(colors.dtype, np.integer) or rgb.max() > 1.0):
        rgb = rgb / 255.0

    if opacity is not None:
        opacity = opacity.astype(np.float32, copy=False)
    else:
        opacity = np.ones((num_points,), dtype=np.float32)

    if opacity.size > 0 and opacity.min() >= 0.0 and opacity.max() <= 1.0:
        eps = 1e-6
        opacity = np.clip(opacity, eps, 1.0 - eps)
        opacity_log = np.log(opacity / (1.0 - opacity))

    positions = positions.astype(np.float32, copy=False)
    scales = scales.astype(np.float32, copy=False)
    rotations = rotations.astype(np.float32, copy=False)
    scales_log = np.log(np.clip(scales, 1e-8, None))

    data = {
        'vertex': {
            'x': positions[:, 0],
            'y': positions[:, 1],
            'z': positions[:, 2],
            'nx': np.zeros((num_points,), dtype=np.float32),
            'ny': np.zeros((num_points,), dtype=np.float32),
            'nz': np.zeros((num_points,), dtype=np.float32),
            'f_dc_0': rgb[:, 0],
            'f_dc_1': rgb[:, 1],
            'f_dc_2': rgb[:, 2],
            'opacity': opacity_log,
            'scale_0': scales_log[:, 0],
            'scale_1': scales_log[:, 1],
            'scale_2': scales_log[:, 2],
            'rot_0': rotations[:, 0],
            'rot_1': rotations[:, 1],
            'rot_2': rotations[:, 2],
            'rot_3': rotations[:, 3],
        }
    }

    utils3d.np.write_ply(save_path, data=data)




def read_image(
    path: Union[str, os.PathLike, IO[bytes]],
    size: Optional[Union[int, Tuple[int, int]]] = None,
) -> np.ndarray:
    """
    Read a image, return uint8 RGB array of shape (H, W, 3).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()  
    else:
        data = path.read()
    image = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if size is not None:
        if isinstance(size, tuple):
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        else:
            height, width = image.shape[:2]
            height, width = min(size, int(size * height / width)), min(size, int(size * width / height))
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image



def write_image(path: Union[str, os.PathLike, IO], image: np.ndarray, quality: int = 95):
    """
    Write a image, input uint8 RGB array of shape (H, W, 3).
    """
    
    data = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def read_video(path: Union[str, os.PathLike], size: Optional[Union[int, Tuple[int, int]]] = None, start: int = None, end: int = None, skip: int = None) -> tuple[np.ndarray, dict]:
    """
    Read a video, return uint8 RGB array of shape (T, H, W, 3).
    """
    video = cv2.VideoCapture()
    video.open(str(path))
    frames = []
    fps = video.get(cv2.CAP_PROP_FPS)
    i = 0
    while True:
        ret, frame = video.read()
        if not ret:
            break
        if start is not None and i < start:
            i += 1
            continue
        if end is not None and i >= end:
            break
        if i % (skip or 1) != 0:
            i += 1
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if size is not None:
            if isinstance(size, tuple):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            else:
                scale_factor = min(size / frame.shape[0], size / frame.shape[1])
                frame = cv2.resize(frame, (round(frame.shape[1] * scale_factor), round(frame.shape[0] * scale_factor)), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        i += 1
    video.release()

    meta_info = {
        'fps': fps,
    }
    return np.stack(frames, axis=0), meta_info


def read_image_folder(path_or_pattern: Union[str, os.PathLike], size: Optional[Union[int, Tuple[int, int]]] = None, start: int = None, end: int = None, skip: int = None, suffices: list[str] | None = None) -> tuple[list[np.ndarray], list[Path]]:
    "Read images in a folder or by wildcard pattern, return list of uint8 RGB array and list of image paths, sorted by filepath"
    images: list[np.ndarray] = []
    if suffices is None:
        suffices = ['jpg', 'png', 'jpeg', 'PNG', 'JPG', 'JPEG']
    
    if '*' in str(path_or_pattern):
        image_paths = sorted(Path().glob(path_or_pattern))
    else:
        image_paths = sorted(p for suffix in suffices for p in Path(path_or_pattern).rglob(f'*.{suffix}'))
        
    image_paths = image_paths[start:end:skip]
    for i in range(len(image_paths)):
        images.append(read_image(image_paths[i], size=size))
    return images, image_paths


def colorize_depth_maps(depth_maps: list[np.ndarray]) -> list[np.ndarray] | np.ndarray:
    """Colorize maps with one shared depth scale, preserving each resolution."""
    if all(depth.shape == depth_maps[0].shape for depth in depth_maps):
        return utils3d.np.colorize_depth_map(np.stack(depth_maps))

    pixels = np.concatenate([depth.reshape(-1) for depth in depth_maps])
    colors = utils3d.np.colorize_depth_map(pixels.reshape(1, -1)).reshape(-1, 3)
    offsets = np.cumsum([depth.size for depth in depth_maps[:-1]])
    return [color.reshape(*depth.shape, 3)
            for color, depth in zip(np.split(colors, offsets), depth_maps)]


def write_video(
    path: str | os.PathLike,
    video_frames: list[np.ndarray] | np.ndarray,
    fps: int = 30,
    codec: str = 'libx264',
    crf: int = 22,
    preset: str = 'medium',
    bitrate: str | None = None,
    ffmpeg_params: list[str] | None = None,
    **kwargs,
):
    """Write RGB frames to a video with higher compression by default."""
    import imageio

    size = video_frames[0].shape[:2]
    if any(frame.shape[:2] != size for frame in video_frames):
        # A video needs a common frame size. Pad mixed-resolution frames
        # instead of stretching them to the first frame's aspect ratio.
        height = max(frame.shape[0] for frame in video_frames)
        width = max(frame.shape[1] for frame in video_frames)
        height += height % 2
        width += width % 2
        video_frames = [
            cv2.copyMakeBorder(frame, 0, height - frame.shape[0],
                               0, width - frame.shape[1], cv2.BORDER_CONSTANT)
            for frame in video_frames
        ]
    else:
        size_2 = (size[0] - size[0] % 2, size[1] - size[1] % 2)
        if size_2 != size:
            video_frames = [cv2.resize(frame, (size_2[1], size_2[0]), interpolation=cv2.INTER_AREA) for frame in video_frames]

    # Build ffmpeg params for better compression (CRF-based) and compatibility.
    if ffmpeg_params is None:
        ffmpeg_params = ['-crf', str(crf), '-preset', preset, '-movflags', '+faststart']
        if bitrate:
            ffmpeg_params += ['-b:v', str(bitrate)]

    imageio.mimwrite(
        path,
        video_frames,
        fps=fps,
        codec=codec,
        ffmpeg_params=ffmpeg_params,
        **kwargs,
    )


@contextmanager
def video_writer(path: str | os.PathLike, fps: float, *, crf: int = 20) -> Iterator[Callable[[np.ndarray], None]]:
    """Stream fixed-size RGB uint8 frames without retaining the clip or resizing odd dimensions."""
    import imageio

    writer = None
    size = None

    def append(frame: np.ndarray) -> None:
        nonlocal writer, size
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError('Video frames must be H x W x 3 uint8 RGB arrays.')
        if size is None:
            size = frame.shape[:2]
            pixel_format = 'yuv444p' if any(dimension % 2 for dimension in size) else 'yuv420p'
            writer = imageio.get_writer(path, format='FFMPEG', mode='I', fps=fps, codec='libx264', pixelformat=pixel_format, macro_block_size=1, ffmpeg_params=['-crf', str(crf), '-preset', 'medium', '-movflags', '+faststart', '-threads', '2'])
        elif frame.shape[:2] != size:
            raise ValueError(f'Video frame size changed from {size} to {frame.shape[:2]}.')
        writer.append_data(frame)

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Video FPS must be finite and positive.')
    try:
        yield append
    finally:
        if writer is not None:
            writer.close()


def read_depth(path: Union[str, os.PathLike, IO]) -> np.ndarray:
    """
    Read a depth image, return float32 depth array of shape (H, W).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    pil_image = Image.open(io.BytesIO(data))
    near = float(pil_image.info.get('near'))
    far = float(pil_image.info.get('far'))
    unit = float(pil_image.info.get('unit')) if 'unit' in pil_image.info else None
    depth = np.array(pil_image)
    mask_nan, mask_inf = depth == 0, depth == 65535
    depth = (depth.astype(np.float32) - 1) / 65533
    depth = near ** (1 - depth) * far ** depth 
    if unit is not None:
        depth = depth * unit
    depth[mask_nan] = np.nan
    depth[mask_inf] = np.inf
    return depth


def write_depth(
    path: Union[str, os.PathLike, IO[bytes]], 
    depth: np.ndarray, 
    max_range: float = 1e5,
    compression_level: int = 7,
):
    """
    Encode and write a depth image as 16-bit PNG format.
    ### Parameters:
    - `path: Union[str, os.PathLike, IO]`
        The file path or file object to write to.
    - `depth: np.ndarray`
        The depth array, float32 array of shape (H, W).
    - `unit: float = None`
        The unit of the depth values.
    
    Depth values are encoded as follows:
    - 0: unknown
    - 1 ~ 65534: depth values in logarithmic
    - 65535: infinity
    
    metadata is stored in the PNG file as text fields:
    - `near`: the minimum depth value
    - `far`: the maximum depth value
    - `unit`: the unit of the depth values (optional)
    """
    mask_values, mask_nan, mask_inf = np.isfinite(depth), np.isnan(depth),np.isinf(depth)

    depth = depth.astype(np.float32)
    mask_finite = depth
    near = max(depth[mask_values].min(), 1e-5)
    far = max(near * 1.1, min(depth[mask_values].max(), near * max_range))
    depth = 1 + np.round((np.log(np.nan_to_num(depth, nan=0).clip(near, far) / near) / np.log(far / near)).clip(0, 1) * 65533).astype(np.uint16) # 1~65534
    depth[mask_nan] = 0
    depth[mask_inf] = 65535

    pil_image = Image.fromarray(depth)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text('near', str(near))
    pnginfo.add_text('far', str(far))
    pil_image.save(path, pnginfo=pnginfo, compress_level=compression_level)


def write_depth_video(
    output_path: str | os.PathLike, 
    depth_frames: np.ndarray | list[np.ndarray], 
    fps: int = 30, 
    bitdepth: Literal[12, 16] = 12, 
    max_depth_range: float = 1e5
):
    """
    Write depth frames to a MKV video file using FFV1 codec with log mapping.

    Args:
        output_path (str | os.PathLike): Path to the output video file.
        depth_frames (np.ndarray | list[np.ndarray]): Depth frames to write. 
            Float32 array of shape (N, H, W) or list of (H, W) arrays.
            Invalid/Infinite depths should be represented as np.nan/np.inf.
        fps (int): Frames per second for the output video.
        bitdepth (Literal[12, 16]): Bit depth for encoding (12 or 16).
        max_depth_range (float): Maximum depth range ratio (far/near).
    """
    import av
    
    pix_fmt = {12: 'gray12le', 16: 'gray16le'}[bitdepth]
    max_value = {12: 4095, 16: 65535}[bitdepth]
    
    container = av.open(output_path, mode='w')
    
    stream = container.add_stream('ffv1', rate=fps)
    stream.width, stream.height = depth_frames[0].shape[1], depth_frames[0].shape[0]
    stream.pix_fmt = pix_fmt

    if isinstance(depth_frames, list):
        depth_frames = np.stack(depth_frames, axis=0)

    depth_frames[depth_frames < 0] = np.nan
    nan_mask = np.isnan(depth_frames)
    inf_mask = np.isinf(depth_frames)

    depth_frames = np.where(np.isfinite(depth_frames), depth_frames, np.nan)
    near, far = float(np.nanmin(depth_frames)), float(np.nanmax(depth_frames))
    far = max(near * 1.1, min(far, near * max_depth_range))

    depth_frames_uint16 = 1 + np.round(np.clip(np.log(depth_frames / near) / np.log(far / near), 0., 1.) * (max_value - 2)).astype(np.uint16)
    depth_frames_uint16[nan_mask] = 0
    depth_frames_uint16[inf_mask] = max_value

    depth_metadata = {'near': near, 'far': far, 'bitdepth': bitdepth}
    container.metadata['DESCRIPTION'] = json.dumps(depth_metadata)
    
    for frame_uint16 in depth_frames_uint16:
        frame = av.VideoFrame.from_ndarray(frame_uint16, format=pix_fmt)
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()


def read_depth_video(input_path: str | os.PathLike) -> list[np.ndarray]:
    """
    Read depth frames from a MKV video file using FFV1 codec with log mapping.
    Args:
        input_path (str | os.PathLike): Path to the input video file.
    Returns:
        list[np.ndarray]: List of depth frames read from the video.
    """
    container = av.open(input_path)
    depth_metadata = json.loads(container.metadata['DESCRIPTION'])

    near, far, bitdepth = depth_metadata['near'], depth_metadata['far'], depth_metadata['bitdepth']
    pix_fmt = {12: 'gray12le', 16: 'gray16le'}[bitdepth]
    max_value = {12: 4095, 16: 65535}[bitdepth]

    depth_frames = []
    for frame in container.decode(video=0):
        depth_frame_uint16 = frame.to_ndarray(format=pix_fmt)
        mask_nan = depth_frame_uint16 == 0
        mask_inf = depth_frame_uint16 == max_value
        depth_frame = (depth_frame_uint16 - 1).astype(np.float32) / (max_value - 2)
        depth_frame = near ** (1. - depth_frame) * far ** depth_frame
        depth_frame[mask_nan] = np.nan
        depth_frame[mask_inf] = np.inf
        depth_frames.append(depth_frame)
    container.close()
    return depth_frames


def read_segmentation(path: Union[str, os.PathLike, IO[bytes]]) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Read a segmentation mask
    ### Parameters:
    - `path: Union[str, os.PathLike, IO]`
        The file path or file object to read from.
    ### Returns:
    - `Tuple[np.ndarray, Dict[str, int]]`
        A tuple containing:
        - `mask`: uint8 or uint16 numpy.ndarray of shape (H, W).
        - `labels`: Dict[str, int]. The label mapping, a dictionary of {label_name: label_id}.
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    pil_image = Image.open(io.BytesIO(data))
    labels = json.loads(pil_image.info['labels']) if 'labels' in pil_image.info else None
    mask = np.array(pil_image)
    return mask, labels


def write_segmentation(path: Union[str, os.PathLike, IO[bytes]], mask: np.ndarray, labels: Dict[str, int] = None, compression_level: int = 7):
    """
    Write a segmentation mask and label mapping, as PNG format.
    ### Parameters:
    - `path: Union[str, os.PathLike, IO]`
        The file path or file object to write to.
    - `mask: np.ndarray`
        The segmentation mask, uint8 or uint16 array of shape (H, W).
    - `labels: Dict[str, int] = None`
        The label mapping, a dictionary of {label_name: label_id}.
    - `compression_level: int = 7`
        The compression level for PNG compression.
    """
    assert mask.dtype == np.uint8 or mask.dtype == np.uint16, f"Unsupported dtype {mask.dtype}"
    pil_image = Image.fromarray(mask)
    pnginfo = PngImagePlugin.PngInfo()
    if labels is not None:
        labels_json = json.dumps(labels, ensure_ascii=True, separators=(',', ':'))
        pnginfo.add_text('labels', labels_json)
    pil_image.save(path, pnginfo=pnginfo, compress_level=compression_level)



def read_normal_map(path: Union[str, os.PathLike, IO], flip_yz: bool = False) -> np.ndarray:
    """
    Read a normal image, return float32 normal array of shape (H, W, 3).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    normal = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    mask_nan = np.all(normal == 0, axis=-1)
    normal = (normal.astype(np.float32) / 65535 - 0.5) * 2
    if flip_yz:
        normal = normal * [1.0, -1.0, -1.0]
    normal = normal / (np.sqrt(np.square(normal[..., 0]) + np.square(normal[..., 1]) + np.square(normal[..., 2])) + 1e-12)[:, :, None]
    normal[mask_nan] = np.nan
    return normal


def write_normal_map(path: Union[str, os.PathLike, IO[bytes]], normal: np.ndarray, compression_level: int = 7, flip_yz: bool = False):
    """
    Write a normal map, input float32 normal array of shape (H, W, 3).
    """
    mask_nan = np.isnan(normal).any(axis=-1)
    if flip_yz:
        normal = normal * [1.0, -1.0, -1.0]
    normal = ((normal * 0.5 + 0.5).clip(0, 1) * 65535).astype(np.uint16)
    normal[mask_nan] = 0
    data = cv2.imencode('.png', cv2.cvtColor(normal, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, compression_level])[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def read_point_map(path: Union[str, os.PathLike, IO[bytes]]) -> np.ndarray:
    """
    Read a point map (exr), return float32 point array of shape (H, W, 3).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    points = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    return points


def write_point_map(path: Union[str, os.PathLike, IO[bytes]], points: np.ndarray, precision: Literal['float', 'half'] = 'float', compression: Literal['zip', 'dwaa'] = 'zip'):
    """
    Write a point map (exr), input float32 point array of shape (H, W, 3).
    """
    exr_type = cv2.IMWRITE_EXR_TYPE_FLOAT if precision == 'float' else cv2.IMWRITE_EXR_TYPE_HALF    
    compression_flag = cv2.IMWRITE_EXR_COMPRESSION_ZIP if compression == 'zip' else cv2.IMWRITE_EXR_COMPRESSION_DWAA
    data = cv2.imencode('.exr', cv2.cvtColor(points, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_EXR_TYPE, exr_type, cv2.IMWRITE_EXR_COMPRESSION, compression_flag])[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def read_probability_map(path: Union[str, os.PathLike, IO[bytes]]) -> np.ndarray:
    """
    Read a probability map (8-bit png), return float32 array of shape (H, W) with values in [0, 1].
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    prob_map = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if prob_map.ndim == 3 and prob_map.shape[2] == 3:
        prob_map = cv2.cvtColor(prob_map, cv2.COLOR_BGR2RGB)
    return prob_map.astype(np.float32) / 255


def write_probability_map(path: Union[str, os.PathLike, IO[bytes]], prob_map: np.ndarray, compression_level: int = 7):
    """
    Write a probability map (8-bit png), input float32 array of shape (H, W) with values in [0, 1].
    """
    prob_map_uint8 = (prob_map.clip(0, 1) * 255).astype(np.uint8)
    data = cv2.imencode('.png', prob_map_uint8, [cv2.IMWRITE_PNG_COMPRESSION, compression_level])[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def write_iuv_map(path: Union[str, os.PathLike, IO[bytes]], i_map: np.ndarray, uv_map: np.ndarray):
    """
    Write an IUV map as an RGB uint16 png.
    - I map: (H, W) int32 array of indices;
    - UV map: (H, W, 2) float32 array of UV coordinates.
    """
    # duvdx = np.abs(uv_map[1:-1, 1:] - uv_map[1:-1, :-1])
    # duvdy = np.abs(uv_map[1:, 1:-1] - uv_map[:-1, 1:-1])
    # duv = np.pad(np.minimum(np.maximum(duvdx[:, 1:], duvdx[:, :-1]), np.maximum(duvdy[1:, :], duvdy[:-1, :])), ((1, 1), (1, 1), (0, 0)), mode='edge')
    # n_digits = np.ceil(-np.log2(duv + 1e-12)).clip(4, 6).astype(np.uint16)
    # bit_mask = 65535 << (16 - n_digits)
    r, g = i_map.astype('<u4').view(np.uint16).reshape((*i_map.shape, 2)).transpose(2, 0, 1)
    b = (uv_map.clip(0, 1) * 255).astype(np.uint8).view('<u2').squeeze(-1)

    data = cv2.imencode('.png', np.stack([b, g, r], axis=-1))[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def write_index_map(path: Union[str, os.PathLike, IO[bytes]], id_map: np.ndarray):
    """
    Write an IUV map as an RGB uint16 png.
    - I map: (H, W) int32 array of indices;
    - UV map: (H, W, 2) float32 array of UV coordinates.
    """
    bgr = id_map.astype('<u4').view(np.uint8).reshape((*id_map.shape, 4))[:, :, :3]
    data = cv2.imencode('.png', bgr)[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)


def read_index_map(path: Union[str, os.PathLike, IO[bytes]]) -> np.ndarray:
    """
    Read an index map from an RGB uint16 png, return int32 array of shape (H, W).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    id_map = np.concatenate([
        bgr, 
        np.zeros((*bgr.shape[:2], 1), dtype=np.uint8)
    ], axis=-1).view('<u4').astype(np.int32).squeeze(-1)
    id_map[id_map == 0xFFFFFF] = -1
    return id_map


def read_iuv_map(path: Union[str, os.PathLike, IO[bytes]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read an IUV map from an RGB uint16 png
    - I map: (H, W) int32 array of indices;
    - UV map: (H, W, 2) float32 array of UV coordinates. 
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    data = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    b, g, r = data[..., 0], data[..., 1], data[..., 2]
    i_map = np.stack([r, g], axis=-1).view('<u4').astype(np.int32).squeeze(-1)
    uv_map = b.astype('<u2').view(np.uint8).astype(np.float32) / 65535.
    return i_map, uv_map


def read_mask(path: Union[str, os.PathLike, IO[bytes]]) -> np.ndarray:
    """
    Read a binary mask, return bool array of shape (H, W).
    """
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if len(mask.shape) == 3:
        mask = mask[..., 0]
    return mask > 0


def write_mask(path: Union[str, os.PathLike, IO[bytes]], mask: np.ndarray, compression_level: int = 7):
    """
    Write a binary mask, input bool array of shape (H, W).
    """
    assert mask.dtype == bool, f"Mask must be bool array, got {mask.dtype}"
    mask = (mask.astype(np.uint8) * 255).astype(np.uint8)
    data = cv2.imencode('.png', mask, [cv2.IMWRITE_PNG_COMPRESSION, compression_level])[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)



JSON_TYPE = Union[str, int, float, bool, None, Dict[str, "JSON"], List["JSON"]]


def read_json(path: Union[str, os.PathLike, IO[str]]) -> JSON_TYPE:
    if isinstance(path, (str, os.PathLike)):
        text = Path(path).read_text()
    else:
        text = path.read()
    return json.loads(text)


def write_json(path: Union[str, os.PathLike, IO[str]], content: JSON_TYPE, **kwargs):
    text = json.dumps(content, **kwargs)
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_text(text)
    else:
        path.write(text)
