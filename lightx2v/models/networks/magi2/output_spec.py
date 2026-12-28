# SPDX-License-Identifier: Apache-2.0
"""Official MAGI-2 output presets shared by request validation and generation."""

# Width, height. The preset name is a resolution class, not a fixed short edge.
MAGI2_SIZES = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
MAGI2_FRAME_RATES = (25.0, 12.5)
MAGI2_FPS = 25.0
MAGI2_AUDIO_SAMPLE_RATE = 44100
MAGI2_AUDIO_DOWNSAMPLE = 1024
MAGI2_AUDIO_LATENT_FPS = MAGI2_AUDIO_SAMPLE_RATE / MAGI2_AUDIO_DOWNSAMPLE
