import mimetypes
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.parse import quote

from fastapi import Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError
from starlette.background import BackgroundTask

from sd_models.models import DEFAULT_UPSCALER, Sampler


@dataclass(frozen=True)
class GenerationForm:
    config: Path | None
    preset: str | None
    width: int | None
    height: int | None
    steps: int | None
    prompt: str
    seed: int
    output: str | None
    sampler: Sampler | None = None

    def overrides(self) -> dict[str, str]:
        return {
            key: str(value)
            for key, value in {
                "width": self.width,
                "height": self.height,
                "steps": self.steps,
                "sampler": self.sampler,
            }.items()
            if value is not None
        }


@dataclass(frozen=True)
class ImageOutputForm:
    output: str


@dataclass(frozen=True)
class CannyForm:
    low_threshold: int
    high_threshold: int
    output: str


@dataclass(frozen=True)
class UpscaleForm:
    scale: float
    model_path: Path
    output: str


def generation_form(
    prompt: Annotated[str, Form()],
    config: Annotated[Path | None, Form()] = None,
    preset: Annotated[str | None, Form()] = None,
    width: Annotated[int | None, Form()] = None,
    height: Annotated[int | None, Form()] = None,
    steps: Annotated[int | None, Form()] = None,
    seed: Annotated[int, Form()] = -1,
    output: Annotated[str | None, Form()] = None,
    sampler: Annotated[Sampler | None, Form()] = None,
) -> GenerationForm:
    return GenerationForm(config, preset, width, height, steps, prompt, seed, output, sampler)


def depth_form(
    output: Annotated[str, Form()] = "depth.png",
) -> ImageOutputForm:
    return ImageOutputForm(output)


def pose_form(
    output: Annotated[str, Form()] = "pose.png",
) -> ImageOutputForm:
    return ImageOutputForm(output)


def canny_form(
    low_threshold: Annotated[int, Form(alias="low-threshold")] = 100,
    high_threshold: Annotated[int, Form(alias="high-threshold")] = 200,
    output: Annotated[str, Form()] = "canny.png",
) -> CannyForm:
    return CannyForm(low_threshold, high_threshold, output)


def upscale_form(
    scale: Annotated[float, Form()] = 4,
    model_path: Annotated[Path, Form(alias="model-path")] = DEFAULT_UPSCALER,
    output: Annotated[str, Form()] = "upscaled.png",
) -> UpscaleForm:
    return UpscaleForm(scale, model_path, output)


def image_options(
    cfg: Annotated[float | None, Form()] = None,
    batch_size: Annotated[int | None, Form(alias="batch-size")] = None,
    vae_tiling: Annotated[bool | None, Form(alias="vae-tiling")] = None,
    upscale: Annotated[str | None, Form()] = None,
    upscale_model_path: Annotated[Path | None, Form(alias="upscale-model-path")] = None,
) -> dict[str, object]:
    return {
        "cfg": cfg,
        "batch_size": batch_size,
        "vae_tiling": vae_tiling,
        "upscale": "4" if upscale == "" else upscale,
        "upscale_model_path": upscale_model_path,
    }


def int8_options(
    options: Annotated[dict[str, object], Depends(image_options)],
    model_path: Annotated[Path | None, Form(alias="model-path")] = None,
    encoder_path: Annotated[Path | None, Form(alias="encoder-path")] = None,
    vae_path: Annotated[Path | None, Form(alias="vae-path")] = None,
    components_path: Annotated[Path | None, Form(alias="components-path")] = None,
    negative_prompt: Annotated[str | None, Form(alias="negative-prompt")] = None,
) -> dict[str, object]:
    return options | {
        "model_path": model_path,
        "encoder_path": encoder_path,
        "vae_path": vae_path,
        "components_path": components_path,
        "negative_prompt": negative_prompt,
    }


def image_to_image_options(
    options: Annotated[dict[str, object], Depends(image_options)],
    strength: Annotated[float | None, Form()] = None,
) -> dict[str, object]:
    return options | {"strength": strength}


def flux_options(
    model: Annotated[str | None, Form()] = None,
    sequential: Annotated[bool | None, Form()] = None,
) -> dict[str, object]:
    return {"model": model, "sequential": sequential}


def sdxl_options(
    negative_prompt: Annotated[str | None, Form(alias="negative-prompt")] = None,
    scheduler: Annotated[str | None, Form()] = None,
    prediction_type: Annotated[str | None, Form(alias="prediction-type")] = None,
) -> dict[str, object]:
    return {
        "negative_prompt": negative_prompt,
        "scheduler": scheduler,
        "prediction_type": prediction_type,
    }


def minimax_options(
    frames: Annotated[int | None, Form()] = None,
) -> dict[str, object]:
    return {"frames": frames}


def overrides(*options: dict[str, object]) -> dict[str, str]:
    return {
        key: str(value)
        for option in options
        for key, value in option.items()
        if value is not None
    }


def validate_call[T](operation: Callable[[], T]) -> T:
    try:
        return operation()
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def read_upload(upload: UploadFile) -> Image.Image:
    try:
        upload.file.seek(0)
        with Image.open(upload.file) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid image upload: {upload.filename}"
        ) from exc


def safe_filename(name: str, fallback: str) -> str:
    filename = Path(name.replace("\\", "/")).name
    filename = filename.replace("\r", "_").replace("\n", "_")
    return filename or fallback


def _file_chunks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            yield chunk


def stream_file(
    path: Path,
    filename: str,
    temporary: TemporaryDirectory[str],
    media_type: str | None = None,
) -> StreamingResponse:
    disposition = f"attachment; filename*=UTF-8''{quote(filename, safe='')}"
    return StreamingResponse(
        _file_chunks(path),
        media_type=media_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
        headers={"Content-Disposition": disposition},
        background=BackgroundTask(temporary.cleanup),
    )


def image_response(images: list[Image.Image], output: str) -> StreamingResponse:
    if not images:
        raise HTTPException(status_code=500, detail="Generation returned no images")

    filename = safe_filename(output, "output.png")
    temporary = TemporaryDirectory()
    root = Path(temporary.name)
    if len(images) == 1:
        path = root / filename
        images[0].save(path)
        return stream_file(path, filename, temporary)

    image_names: list[str] = []
    for index, image in enumerate(images, start=1):
        image_name = Path(filename).with_stem(f"{Path(filename).stem}-{index}").name
        image.save(root / image_name)
        image_names.append(image_name)
    archive_name = f"{Path(filename).stem}.zip"
    archive = root / archive_name
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for image_name in image_names:
            zipped.write(root / image_name, image_name)
    return stream_file(archive, archive_name, temporary, "application/zip")


def map_response(image: Image.Image, output: str) -> StreamingResponse:
    return image_response([image], output)


InitImages = Annotated[list[UploadFile], File(alias="init-image")]
SingleImageUpload = Annotated[UploadFile, File()]
UpscaleImages = Annotated[list[UploadFile], File()]


__all__ = [
    "CannyForm",
    "GenerationForm",
    "ImageOutputForm",
    "InitImages",
    "SingleImageUpload",
    "UpscaleImages",
    "UpscaleForm",
    "canny_form",
    "depth_form",
    "flux_options",
    "generation_form",
    "image_to_image_options",
    "image_options",
    "image_response",
    "map_response",
    "minimax_options",
    "overrides",
    "pose_form",
    "read_upload",
    "safe_filename",
    "sdxl_options",
    "stream_file",
    "upscale_form",
    "validate_call",
]
