import torch
from nesy_stop_go.network import DepthCycleConcepts

def forward_all(model: DepthCycleConcepts, visual, cf, cp, summary, has_signal, base_obs, sig_red, sig_green=0.0):
    cx = torch.cat([visual, cf, cp[:, None]], 1)
    base_at = torch.sigmoid(model.curb(cx).squeeze(-1))
    base_rel = torch.sigmoid(model.relevance(visual).squeeze(-1)) * has_signal
    corr = 0.75 * torch.tanh(model.depth_context(torch.cat([visual, summary], 1)))
    rel = torch.sigmoid(torch.logit(base_rel.clamp(1e-4, 1 - 1e-4)) + corr[:, 0]) * has_signal
    curb = torch.sigmoid(torch.logit(base_at.clamp(1e-4, 1 - 1e-4)) + corr[:, 1])
    wl = torch.sigmoid(model.white_line_head(cx).squeeze(-1))
    cr = torch.sigmoid(model.looking_at_crossing(cx).squeeze(-1))
    wl_stop = wl * cr
    sig_stop = sig_red * rel * curb
    curb_stop = curb * (1.0 - sig_green * rel)
    stop_score = 1.0 - (1.0 - sig_stop) * (1.0 - curb_stop) * (1.0 - wl_stop)
    return curb, rel, wl, cr, stop_score

def curb_forward_from_pooled(curb_mod, pf, pg):
    front = curb_mod.project(pf)
    bottom = curb_mod.project(pg)
    cf = torch.cat([front, bottom, torch.zeros((len(pf), 32), device=pf.device)], 1)
    cp = torch.sigmoid(curb_mod.head(cf).squeeze(-1)) * torch.sigmoid(curb_mod.approach_guard(cf).squeeze(-1))
    return cf, cp

VAL_CLIPS = [
    "02-05m34s-05m36s.mp4",
    "09-22m05s-22m09s.mp4",
    "104953-01-02m02s-02m07s-white-line.mp4",
    "104953-02-02m21s-03m01s-traffic-light.mp4",
    "104953-05-07m37s-07m39s.mp4",
    "104953-07-09m13s-09m15s.mp4",
]
