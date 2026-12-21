"""The official Wan 2.1 video decoder (third_party/wan/vae.py, unchanged), timed one latent frame at a time."""
import os, importlib.util, torch
from wan_dit import Timeline
_s = importlib.util.spec_from_file_location("official_vae", os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "wan", "vae.py")); V = importlib.util.module_from_spec(_s); _s.loader.exec_module(V)


def build_decoder(device, dtype, weights=None):
    with torch.device("meta"): m = V.WanVAE_(dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True])
    m.encoder = torch.nn.Identity(); m = m.to_empty(device="cpu"); torch.manual_seed(0)
    if weights:
        from safetensors.torch import load_file
        m.load_state_dict({k: v.float() for k, v in load_file(weights).items() if not k.startswith("encoder.")})
    else:
        for n, p in m.named_parameters(): p.data.zero_() if n.endswith("bias") else p.data.fill_(1.0) if n.endswith("gamma") else p.data.normal_(0, p[0].numel() ** -.5)
    return m.eval().requires_grad_(False).to(device=device, dtype=dtype)


def decode_timed(m, z, cuda=True):
    """The official loop with a time mark after each latent frame. The first gives 1 video frame, every later one 4. -> video, ms per latent frame"""
    m.clear_cache(); t = Timeline(cuda); t.start(); x = m.conv2(z); out = []
    for i in range(z.shape[2]): m._conv_idx = [0]; out.append(m.decoder(x[:, :, i:i + 1], feat_cache=m._feat_map, feat_idx=m._conv_idx)); t(i)
    _, ms = t.stop(); m.clear_cache(); return torch.cat(out, 2), [ms[i] for i in range(z.shape[2])]
