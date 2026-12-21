"""Checks that need no GPU. python tests.py model | python tests.py decoder | python tests.py model weights.safetensors
model: our transformer equals the official Wan code, and how far FP16 is from 32 bits. decoder: timed decoding equals the official decode."""
import sys, types, os, warnings, torch; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm()); what = sys.argv[1] if len(sys.argv) > 1 else "all"; W = sys.argv[2] if len(sys.argv) > 2 else None; torch.manual_seed(0)
if what in ("model", "all"):
    import wan_dit as ours
    sys.path.insert(0, os.path.join(HERE, "third_party"))
    for n, k in (("diffusers", {}), ("diffusers.configuration_utils", dict(ConfigMixin=object, register_to_config=lambda f: f)), ("diffusers.models", {}), ("diffusers.models.modeling_utils", dict(ModelMixin=torch.nn.Module))): m = types.ModuleType(n); m.__dict__.update(k); sys.modules[n] = m  # the official file needs diffusers only for loading
    import wan.model as official
    official.flash_attention = lambda q, k, v, **_: torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    layers = 30 if W else 2; grid = (2, 6, 8); z, t = torch.randn(16, 2, 12, 16), torch.tensor([900.0]); c = torch.load(os.path.join(HERE, "text", "cat.pt")).float() if W else torch.randn(77, 4096)
    with torch.no_grad():
        a = ours.build("cpu", torch.float32, layers, W)
        for b in a.blocks: b.self_attn.backend = b.cross_attn.backend = "math"
        with torch.device("meta"): o = official.WanModel(dim=1536, ffn_dim=8960, num_heads=12, num_layers=layers)
        o.load_state_dict(a.state_dict(), assign=True); o.freqs = torch.cat([official.rope_params(1024, d) for d in (44, 42, 42)], 1); r = o.eval()([z], t, [c], seq_len=2 * 6 * 8)[0]; del o  # shares the weights, so memory is not doubled
        e64 = rel(a(z, t, c, ours.rope_table(grid, "cpu", torch.complex128)), r); e32 = rel(a(z, t, c, ours.rope_table(grid, "cpu")), r); print(f"difference from the official code: {e64:.1e} (64-bit positions), {e32:.1e} (32-bit positions)", flush=True); assert e64 < 1e-4 and e32 < 1e-4
        for n, p in a.named_parameters():
            if not any(k in n for k in ("time_", "modulation", "norm")): p.data = p.data.half()
        y = a(z, t, c, ours.rope_table(grid, "cpu")); print(f"FP16 against 32 bits, {'real' if W else 'random'} weights: {rel(y, r):.2%}, finite: {bool(y.isfinite().all())}"); assert y.isfinite().all()
if what in ("decoder", "all"):
    from vae import build_decoder, decode_timed
    v = build_decoder("cpu", torch.float32, W if what == "decoder" else None); z = torch.randn(1, 16, 4, 8, 12); x, ms = decode_timed(v, z, cuda=False); r = v.decode(z, [0.0, 1.0]); print(f"timed decoding against the official decode: {rel(x, r):.1e}, output {tuple(x.shape)}"); assert rel(x, r) < 1e-6 and x.shape == (1, 3, 13, 64, 96)
print("PASSED")
