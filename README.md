# sd-models

[models.py](src/sd_models/models.py) defines the raw `Preset` mapping and validated contracts:

- Flux FP8: `FluxSettings`, `TextToImageRequest`, `ImageToImageRequest`.
- Krea 2 FP8: `KreaSettings`, `TextToImageRequest`, `ImageToImageRequest`.
- SDXL: `SdxlSettings`, `SdxlT2IRequest`, `SdxlI2IRequest`.
- MiniMax-H3: `MiniMaxSettings`, `MiniMaxT2VRequest`, `MiniMaxI2VRequest`.
- Shared image upscaling: `UpscaleRequest` for standalone batches; `upscale`
  and `upscale_model_path` on generation settings and requests.

Import them directly from `sd_models` without installing the inference runtime.

The optional `fastapi` extra provides multipart form definitions, upload
decoding and streamed response helpers in `sd_models.api`. It is not imported
by the base `sd_models` package; install `sd-models[fastapi]` to use it.