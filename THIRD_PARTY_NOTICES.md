# Third-Party Notices

VaaniFlow uses official Viswam AI Vachik Spanda TTS models and relies on third-party software/components.

## Viswam AI / Vachik Spanda Models

Models used (not bundled in this repository):

- `viswamaicoe/vachik-spanda-telugu-callcentre-5M` (Telugu)
- `viswamaicoe/vachik-spanda-hindi-5M` (Hindi)
- `viswamaicoe/vachik-spanda-english-5M` (English)

The model cards indicate `license: cc-by-4.0`. Review the official Hugging Face model cards and included license files for the authoritative terms and attribution requirements before public hosting or redistribution.

## PiVo (Apache-2.0)

The Vachik/Spanda runtime design references PiVo (Apache-2.0). The model distributions include `LICENSES/PiVo-Apache-2.0.txt`.

## Opus / FARGAN (BSD-3-Clause)

The FARGAN vocoder components referenced by the model/runtime include an Opus BSD-3-Clause notice. The model distributions include `LICENSES/Opus-BSD-3-Clause.txt`.

## espeak-ng

English G2P uses the `espeak-ng` system binary when installed on the host/container. `espeak-ng` is distributed under its own license by its upstream project.

## Python Dependencies

Python dependencies are listed in `requirements.txt` and are licensed by their respective upstream projects.
