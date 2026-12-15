"""Physical state declarations for Qwen4's paged and recurrent pools."""

from core.contracts.state import StateDecl
from models.qwen4_config import Qwen4Config


PAGED = "kv.paged"
SLOTS = "gdn.slots"


def declarations(cfg: Qwen4Config, page: int, dtype: str, kv_dtype: str, speculative: bool = False) -> list[StateDecl]:
    """Share page IDs and slot checkpoint IDs across their constituent tensors."""
    if page < cfg.ratio or page % cfg.ratio:
        raise ValueError("page size must be divisible by the QSA compression ratio")
    result: list[StateDecl] = []
    for layer, kind in enumerate(cfg.layers):
        slots: dict[str, tuple[tuple[int, ...], str]] = {}
        if kind == "linear_attention":
            slots["conv"] = ((cfg.conv_channels, cfg.gdn_conv - 1), dtype)
            slots["temporal"] = ((cfg.gdn_v_heads, cfg.gdn_v_dim, cfg.gdn_k_dim), "f32")
        else:
            kv = ((page, cfg.kv_heads, cfg.head_dim), "u8" if kv_dtype == "fp8" else kv_dtype)
            index = ((page // cfg.ratio, cfg.index_dim), dtype)
            paged = {"k": kv, "v": kv, "index": index}
            if speculative:
                paged["index_raw"] = ((page, cfg.index_dim), dtype)
            else:
                slots["index_history"] = ((cfg.ratio - 1, cfg.index_dim), dtype)
            result.append(StateDecl(PAGED, layer, paged, "request", page))
        if layer in cfg.ple_layers:
            slots["token_history"] = ((cfg.ngram - 1,), "i64")
            slots["ple_history"] = (((cfg.ple_conv - 1) * cfg.ngram, cfg.hc * cfg.hidden), dtype)
        if slots:
            result.append(StateDecl(SLOTS, layer, slots, "slot", checkpoint_align=64, checkpoint_mode="track"))
    return result
