from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

from PIL import Image
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

type Preset = dict[str, str]
ImageDimension = Annotated[int, Field(ge=32, multiple_of=16)]
SdxlDimension = Annotated[int, Field(ge=32, multiple_of=8)]
GuidanceScale = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Strength = Annotated[float, Field(ge=0, le=1)]
ImageSource = Path | Image.Image
UpscaleFactor = Annotated[float, Field(ge=1, allow_inf_nan=False)]
DEFAULT_UPSCALER = Path("upscalers/RealESRGAN_x4plus.pth")


def _validate_frames(frames: int) -> int:
    if (frames - 5) % 17:
        raise ValueError("MiniMax-H3 frame count must be of the form 17n + 5")
    return frames


VideoDimension = Annotated[int, Field(gt=0, multiple_of=32)]
VideoFrames = Annotated[int, Field(ge=124, le=345), AfterValidator(_validate_frames)]
VideoSteps = Annotated[int, Field(ge=2)]


Sampler = Literal["euler", "dpmpp_2m", "native"]


class GenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    supported_samplers: ClassVar[tuple[Sampler, ...]] = ("euler",)
    sampler: Sampler = "euler"

    @field_validator("sampler")
    @classmethod
    def check_sampler(cls, value: Sampler) -> Sampler:
        if value not in cls.supported_samplers:
            raise ValueError(f"{cls.__name__} supports: {', '.join(cls.supported_samplers)}")
        return value


class MiniMaxSettings(GenerationSettings):
    supported_samplers = ("native",)
    sampler: Sampler = "native"
    family: Literal["minimax"]
    model: Literal["minimax_fp8"]
    model_path: Path
    encoder_path: Path
    clipproj_path: Path | None = None
    width: VideoDimension
    height: VideoDimension
    frames: VideoFrames
    steps: VideoSteps


class MiniMaxT2VRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(pattern=r"\S")
    seed: int = Field(-1, ge=-1, le=2**64 - 1)
    width: VideoDimension | None = None
    height: VideoDimension | None = None
    frames: VideoFrames | None = None
    steps: VideoSteps | None = None


class MiniMaxI2VRequest(MiniMaxT2VRequest):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    init_image: ImageSource


class UpscaleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    images: Annotated[list[ImageSource], Field(min_length=1)]
    scale: float = Field(4, gt=1, allow_inf_nan=False)
    model_path: Path = DEFAULT_UPSCALER


class ImageMapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    image: ImageSource


class CannyRequest(ImageMapRequest):
    low_threshold: int = Field(100, ge=0, le=255)
    high_threshold: int = Field(200, ge=0, le=255)

    @model_validator(mode="after")
    def check_threshold_order(self) -> Self:
        if self.low_threshold >= self.high_threshold:
            raise ValueError("low_threshold must be less than high_threshold")
        return self


class ImageSettings(GenerationSettings):
    steps: PositiveInt
    cfg: GuidanceScale
    batch_size: PositiveInt
    vae_tiling: bool = True
    upscale: UpscaleFactor = 1
    upscale_model_path: Path = DEFAULT_UPSCALER


class SdxlSettings(ImageSettings):
    family: Literal["sdxl"]
    model: str = Field(min_length=1)
    model_path: Path
    save_pipeline: bool = False
    width: SdxlDimension
    height: SdxlDimension
    supported_samplers = ("dpmpp_2m", "euler")
    sampler: Sampler = "dpmpp_2m"
    prediction_type: Literal["epsilon", "v_prediction"] = "epsilon"
    negative_prompt: str = ""
    strength: Strength = 0.5

    @model_validator(mode="before")
    @classmethod
    def legacy_scheduler(cls, values: object) -> object:
        if isinstance(values, dict) and "scheduler" in values:
            values = values.copy()
            values.setdefault("sampler", values.pop("scheduler"))
        return values

    @property
    def scheduler(self) -> Sampler:
        return self.sampler


class Int8Settings(ImageSettings):
    model_path: Path
    vae_path: Path | None = None
    components_path: Path
    width: ImageDimension = 1024
    height: ImageDimension = 1024
    batch_size: PositiveInt = 1
    negative_prompt: str = ""


class MossSettings(Int8Settings):
    family: Literal["moss"]
    model: Literal["moss_int8"]
    encoder_path: Path | None = None
    llm_offload: bool | None = None
    llm_model: str = "qwen3.5-9b-moss"
    supported_samplers = ("euler", "dpmpp_2m")
    strength: Strength = 0.75
    steps: PositiveInt = 50
    cfg: GuidanceScale = 3


class Qwen21Settings(Int8Settings):
    family: Literal["qwen21"]
    model: Literal["qwen21_int8"]
    encoder_path: Path
    steps: PositiveInt = 40
    cfg: GuidanceScale = 1


class KreaSettings(ImageSettings):
    family: Literal["krea2"]
    model: Literal["krea2_fp8"]
    model_path: Path
    components_path: Path
    encoder_path: Path
    width: ImageDimension
    height: ImageDimension
    strength: Strength = 0.75


class FluxSettings(ImageSettings):
    family: Literal["flux"]
    model: Literal["flux_fp8"]
    model_path: Path = Path("flux_models/flux_fp8.safetensors")
    width: ImageDimension
    height: ImageDimension
    strength: Strength = 0.75
    sequential: bool = True
    encoder_device: Literal["cpu"] = "cpu"

    @field_validator("sequential")
    @classmethod
    def check_sequential(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Flux FP8 currently requires sequential execution")
        return value


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str
    seed: int = Field(-1, ge=-1, le=2**64 - 1)
    steps: PositiveInt | None = None
    cfg: GuidanceScale | None = None
    batch_size: PositiveInt | None = None
    upscale: UpscaleFactor | None = None
    upscale_model_path: Path | None = None


class SdxlT2IRequest(ImageRequest):
    width: SdxlDimension | None = None
    height: SdxlDimension | None = None
    negative_prompt: str | None = None


class SdxlI2IRequest(SdxlT2IRequest):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    init_image: ImageSource
    strength: Strength | None = None


class TextToImageRequest(ImageRequest):
    width: ImageDimension | None = None
    height: ImageDimension | None = None


class ImageToImageRequest(TextToImageRequest):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    init_image: ImageSource | Annotated[list[ImageSource], Field(min_length=1)]
    strength: Strength | None = None
