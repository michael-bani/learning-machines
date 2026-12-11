"""Read and write the brain.js files used by the demos."""
import base64
import re
from pathlib import Path

import numpy as np


def load(path, dtype=np.float32):
    text = Path(path).read_text()
    data = re.search(r'="([^"]+)"', text).group(1)
    scale = re.search(r"SCALE=([\d.eE+-]+)", text)
    values = np.frombuffer(base64.b64decode(data), dtype)
    return values / float(scale.group(1)) if scale else values.copy()


def save(path, name, values, scale=None):
    values = np.ascontiguousarray(values)
    text = f'const {name}="{base64.b64encode(values.tobytes()).decode()}";\n'
    if scale:
        text += f"const SCALE={scale:.6f};\n"
    Path(path).write_text(text)


def quantize(weights):
    """int16 weights and the scale that restores them."""
    scale = 32000 / np.abs(weights).max()
    return np.round(weights * scale).astype(np.int16), scale
