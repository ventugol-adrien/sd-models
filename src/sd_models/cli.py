from argparse import ArgumentParser, BooleanOptionalAction
from pathlib import Path

from sd_models.models import DEFAULT_UPSCALER, GenerationSettings, MiniMaxSettings, MossSettings, SdxlSettings


def generation_parser(
    description: str, preset: str, output: str, default_config: Path | None = None,
) -> ArgumentParser:
    parser = ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--preset", default=preset)
    parser.add_argument("--width", type=int, help="Output width")
    parser.add_argument("--height", type=int, help="Output height")
    parser.add_argument("--steps", type=int, help="Number of inference steps")
    settings = {
        "minimax_fp8": MiniMaxSettings,
        "moss_int8": MossSettings,
        "sdxl_juggernaut": SdxlSettings,
    }.get(preset, GenerationSettings)
    parser.add_argument("--sampler", choices=settings.supported_samplers)
    parser.add_argument("--prompt", required=True, help="Generation prompt")
    parser.add_argument("--seed", type=int, default=-1, help="Random seed")
    parser.add_argument("--output", type=Path, default=Path(output))
    return parser


def parser(
    description: str, preset: str, default_config: Path | None = None,
) -> ArgumentParser:
    result = generation_parser(
        description, preset, f"{preset}.png", default_config,
    )
    result.add_argument("--cfg", type=float, help="Guidance scale")
    result.add_argument("--batch-size", "--batch_size", type=int, help="Batch size")
    result.add_argument("--vae-tiling", "--vae_tiling", action=BooleanOptionalAction)
    result.add_argument(
        "--upscale", type=float, nargs="?", const=4,
        help="Scale outputs (1 disables, bare flag uses 4)",
    )
    result.add_argument("--upscale-model-path", type=Path)
    return result


def flux_parser(
    description: str, default_config: Path | None = None,
) -> ArgumentParser:
    result = parser(description, "flux_fp8", default_config)
    result.add_argument("--model", choices=["flux_fp8"])
    result.add_argument("--sequential", action="store_true", default=None)
    return result


def reference_images(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--init-image", type=Path, action="append", required=True,
        help="Repeat for additional references",
    )


def image_inputs(parser: ArgumentParser) -> None:
    reference_images(parser)
    parser.add_argument("--strength", type=float, help="Denoising strength (0 to 1)")


def int8_parser(command: str, default_config: Path | None = None) -> ArgumentParser:
    result = parser(command, command.rsplit("_", 1)[0], default_config)
    result.add_argument("--negative-prompt")
    result.add_argument("--model-path", type=Path)
    result.add_argument("--encoder-path", type=Path)
    result.add_argument("--vae-path", type=Path)
    result.add_argument("--components-path", type=Path)
    if command == "moss_int8_i2i":
        image_inputs(result)
    elif command.endswith("_i2i"):
        reference_images(result)
    return result


def sdxl_parser(
    description: str, default_config: Path | None = None,
) -> ArgumentParser:
    result = parser(description, "sdxl_juggernaut", default_config)
    result.add_argument("--negative-prompt")
    result.add_argument("--scheduler", dest="sampler", choices=SdxlSettings.supported_samplers)
    result.add_argument("--prediction-type", choices=["epsilon", "v_prediction"])
    return result


def map_parser(description: str, output: str) -> ArgumentParser:
    result = ArgumentParser(description=description, allow_abbrev=False)
    result.add_argument("image", type=Path, help="Input image")
    result.add_argument("--output", type=Path, default=Path(output))
    return result


def canny_parser() -> ArgumentParser:
    result = map_parser("Generate Canny edges", "canny.png")
    result.add_argument("--low-threshold", type=int, default=100)
    result.add_argument("--high-threshold", type=int, default=200)
    return result


def minimax_parser(
    description: str, output: str, default_config: Path | None = None,
) -> ArgumentParser:
    result = generation_parser(
        description, "minimax_fp8", output, default_config,
    )
    result.add_argument("--frames", type=int, help="124 to 345 frames in increments of 17")
    return result


def upscale_parser() -> ArgumentParser:
    result = ArgumentParser(description="Real-ESRGAN x4plus image upscaling", allow_abbrev=False)
    result.add_argument("images", type=Path, nargs="+")
    result.add_argument("--scale", type=float, default=4)
    result.add_argument("--model-path", type=Path, default=DEFAULT_UPSCALER)
    result.add_argument("--output", type=Path, default=Path("upscaled.png"))
    return result
