"""Optional NVIDIA Transformers4Rec model and CPU inference."""
from pathlib import Path
import json

import torch

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 20


def build_model(schema_path):
    # Older Dask wraps pandas properties while generating documentation.
    # Python 3.11 cannot inspect those wrapped properties as callables.
    import inspect
    import dask.utils

    original = dask.utils.get_named_args

    def named_args(fn):
        try:
            return original(fn)
        except TypeError:
            if isinstance(getattr(fn, "__wrapped__", None), property):
                return list(inspect.signature(fn, follow_wrapped=False).parameters)
            raise

    dask.utils.get_named_args = named_args
    try:
        from transformers4rec import torch as tr
    finally:
        dask.utils.get_named_args = original

    schema = tr.Schema().from_json(str(schema_path))
    inputs = tr.TabularSequenceFeatures.from_schema(
        schema, max_sequence_length=MAX_LEN, continuous_projection=64,
        aggregation="concat", d_output=64, masking="causal",
    )
    config = tr.XLNetConfig.build(d_model=64, n_head=4, n_layer=2, total_seq_length=MAX_LEN)
    return config.to_torch_model(inputs, tr.NextItemPredictionTask(weight_tying=True))


def load_trans4rec():
    path = ROOT / "artifacts/trans4rec.pt"
    if not path.exists():
        return None
    try:
        model = build_model(ROOT / "artifacts/trans4_schema.json")
    except ImportError:
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def trans4_inputs(prefix, metadata):
    features = getattr(prefix, "features", None)
    if features is None:
        # Interactive sessions have no observed timestamps or categories.
        features = {
            "category": [metadata["item_categories"].get(str(i), 0) for i in prefix],
            "time_diff": [0.0] * len(prefix),
            "hour": [0.0] * len(prefix),
            "weekday": [0.0] * len(prefix),
        }
    values = {"item_id/list": list(prefix)}
    values.update({key + "/list": features[key] for key in ["category", "time_diff", "hour", "weekday"]})
    result = {}
    for key, sequence in values.items():
        sequence = list(sequence)[-MAX_LEN:]
        dtype = torch.long if key in ("item_id/list", "category/list") else torch.float32
        result[key] = torch.tensor([sequence + [0] * (MAX_LEN - len(sequence))], dtype=dtype)
    return result


def score_trans4rec(model, prefix, metadata):
    with torch.inference_mode():
        logits = model(trans4_inputs(prefix, metadata))
        return logits[0, 1:metadata["n_items"] + 1].cpu().numpy()


def trans4_metadata():
    path = ROOT / "artifacts/trans4_features.json"
    return json.loads(path.read_text()) if path.exists() else {}
