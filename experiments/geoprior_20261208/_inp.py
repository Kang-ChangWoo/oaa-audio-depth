"""Model input for evaluation scripts, following the run's own args: plain magnitude spectrograms, or
--pair-feat planes (phase planes from the loader; the constant planes of the --ipd-const control)."""
import torch
from core import pairfeat


def prepare(DM, args):
    """Call BEFORE building the loader. Returns fn(batch, nch, dmode, device) -> model input."""
    kind = args.get("pair_feat") or "none"
    if kind == "none":
        return lambda b, nch, dmode, dev: b["spec"][:, :nch].to(dev)
    if pairfeat.needs_ipd(kind): DM.EMIT_IPD = True
    if pairfeat.needs_dual(kind): DM.EMIT_DUAL = True
    const = torch.load(args["ipd_const"], map_location="cpu")["mean"] if args.get("ipd_const") else None

    def fn(b, nch, dmode, dev):
        sp = b["spec"][:, :nch].to(dev); ipd = None
        if "ipd" in b:
            ipd = b["ipd"][:, :nch].to(dev)
            if const is not None:
                ipd = const[:nch].to(device=dev, dtype=ipd.dtype).unsqueeze(0).expand_as(ipd)
        return pairfeat.build(sp, list(DM._CH[dmode][:nch]), kind, ipd=ipd,
                              spec2=(b["spec2"][:, :nch].to(dev) if "spec2" in b else None))
    return fn
