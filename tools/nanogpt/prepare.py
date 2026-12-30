"""Build two isolated Track 1 trees from a pinned checkout. Never edit the checkout."""
import argparse
from pathlib import Path
import subprocess
import tarfile

REV = "4ea6b937337a4889b8cfe3f38a93d120048d8f71"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected Track 1 source at {old!r}")
    return text.replace(old, new)


def add_nor(root):
    model = root / "model/gpt.py"
    code = replace(model.read_text(encoding="utf8"), "        # Auto-label parameters", """        # Per-channel outer gate only. Preserve the original inner paths and MUDD.
        self.nor_gate = nn.Parameter(torch.zeros(num_layers, model_dim))
        # Auto-label parameters""")
    code = replace(code, "class GPT(nn.Module):", """def nor_merge(skip, state, gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = (torch.sigmoid(-w) * (1 + beta)).clamp_min(1e-3).sqrt()
    write = F.rms_norm(state, (state.size(-1),), eps=1e-5)
    return (alpha * skip.float() + beta * write.float()).to(skip.dtype)


class GPT(nn.Module):""")
    code = replace(code, "            c_fc = mlp_fcs[i]", """            nor_skip = x
            c_fc = mlp_fcs[i]""")
    # The attention-only layer continues before the normal end of the block.
    for indent in (16, 12):
        cache = "\n" + " " * indent + "if i in CACHE_LAYERS:"
        code = replace(code, cache, "\n" + " " * indent +
                       "x = nor_merge(nor_skip, x, self.nor_gate[i])" + cache)
    model.write_text(code, encoding="utf8")
    training = root / "training.py"
    code = replace(training.read_text(encoding="utf8"), "        self.adam_defaults = adam_defaults = dict(",
                   """        # Replicated Adam with the upstream residual coefficient schedule.
        self.param_table["nor_gate"] = self.param_table["resid_lambdas"].copy()
        self.scatter_order.append("nor_gate")
        self.work_order.append("nor_gate")

        self.adam_defaults = adam_defaults = dict(""")
    training.write_text(code, encoding="utf8")


def portable_attention(root):
    # The Clariden container provides FA2. Preserve the original scale and mask
    # for mixed-width heads by zero-padding only the narrower projections.
    source = root / "model/attention.py"
    code = replace(source.read_text(encoding="utf8"), "from kernels import get_kernel",
                   "from flash_attn import flash_attn_varlen_func")
    start = code.index("# Record #360's FA3 build")
    end = code.index("class Yarn", start)
    code = code[:start] + """def padded_attention(q, k, v, **kwargs):
    width = max(q.size(-1), v.size(-1))
    q, k, v_pad = [F.pad(t, (0, width - t.size(-1))) if t.size(-1) < width else t
                   for t in (q, k, v)]
    y = flash_attn_varlen_func(q, k, v_pad, **kwargs)
    return y[..., :v.size(-1)].contiguous()


""" + code[end:]
    source.write_text(replace(code, "flash_attn_interface.flash_attn_varlen_func(",
                              "padded_attention("), encoding="utf8")


def prepare(repo, output, portable):
    for variant in ("baseline", "nor"):
        dest = output / variant
        dest.mkdir(parents=True)
        with subprocess.Popen(["git", "-C", str(repo), "-c", "core.autocrlf=false",
                               "archive", REV, "train_gpt.py",
                               "track_1_short", "data/cached_fineweb10B.py"],
                              stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                for member in archive:
                    if member.isfile():
                        target = dest / member.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.extractfile(member).read())
            if proc.wait():
                raise RuntimeError("Could not export pinned Track 1 source")
        root = dest / "track_1_short"
        if portable:
            portable_attention(root)
        if variant == "nor":
            add_nor(root)
        for path in dest.rglob("*.py"):
            compile(path.read_text(encoding="utf8"), str(path), "exec")
        print(variant, REV, "padded FA2" if portable else "upstream FA3", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    prepare(args.repo, args.output, args.portable)
