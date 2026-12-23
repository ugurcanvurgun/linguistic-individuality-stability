"""Simulated window tables with a planted answer for the tests of follow-ups J to N (not a test module). Same columns as the main window tables
(CANDOR: person, conv, partner, day, size, k, pos, minute, features; SPoRC: host, episode, etype, day, week, size, k, pos, minute, features)."""
import numpy as np
import polars as pl
FEATS = ["i_rate", "you_rate", "um_ratio"]
def sim_candor(P=80, vp=1.0, vq=0.3, vs=0.4, ve=1.0, nwin=8, seed=0, feats=FEATS, calls=(3, 4, 5), setup_shift=None, setup_of=None, later_shift=0.0, setup_attenuation=1.0, group_of=None, group_attenuation=1.0):
    """Planted person variance vp, partner variance vq, person-call (conversation) variance vs, window residual ve (250-word windows; 500-word windows
    carry ve / 2). setup_of(person_index, call_index) -> 0/1 and setup_shift = effect added to every feature of setup 1 calls (planted setup effect);
    later_shift = added to the later half of each person's calls (planted change); setup_attenuation multiplies the person effect in setup 1 calls (planted setup effect on the match)."""
    r = np.random.default_rng(seed)
    nc = r.choice(calls, P)
    theta = {f: r.normal(0, np.sqrt(vp), P) for f in feats}
    partner_eff = {f: r.normal(0, np.sqrt(vq), P) for f in feats}
    rows = []
    for p in range(P):
        for j in range(nc[p]):
            q = int((p + 1 + r.integers(0, P - 1)) % P)
            conv_eff = {f: r.normal(0, np.sqrt(vs)) for f in feats}
            su = setup_of(p, j) if setup_of else 0
            for size, nw, v in ((250, nwin, ve), (500, nwin // 2, ve / 2)):
                for k in range(nw):
                    row = dict(person=f"P{p:03d}", conv=f"C{p:03d}_{j}", partner=f"P{q:03d}", day=int(j * 9 + p % 5), size=size, k=k, pos=k + 1, minute=1.1 * k * (size / 250) + 0.5)
                    for f in feats:
                        shift = (setup_shift if (setup_shift and su) else 0.0) + (later_shift if j >= nc[p] - nc[p] // 2 else 0.0)
                        row[f] = float(theta[f][p] * (setup_attenuation if su else 1.0) * (group_attenuation if group_of and group_of(p) else 1.0) + partner_eff[f][q] + conv_eff[f] + r.normal(0, np.sqrt(v)) + shift)
                    rows.append(row)
    return pl.DataFrame(rows)
def sim_sporc(H=80, vp=1.0, vs=0.5, ve=1.0, nwin=8, seed=1, feats=FEATS[:2], episodes=(3, 4, 5), group_of=None, group_shift=0.0, group_attenuation=1.0):
    """Hosts with solo and guest episodes. group_of(host) -> 0/1; group_shift added to every feature of group 1 hosts' windows (planted group effect)."""
    r = np.random.default_rng(seed)
    ne = r.choice(episodes, H)
    theta = {f: r.normal(0, np.sqrt(vp), H) for f in feats}
    rows = []
    for h in range(H):
        for j in range(ne[h]):
            conv_eff = {f: r.normal(0, np.sqrt(vs)) for f in feats}
            et = "solo" if j % 2 == 0 else "guest"
            g = group_of(h) if group_of else 0
            for size, nw, v in ((250, nwin, ve), (500, nwin // 2, ve / 2)):
                for k in range(nw):
                    row = dict(host=f"H{h:03d}", episode=f"E{h:03d}_{j}", etype=et, day=int(j * 8 + h % 4), week=int(j), size=size, k=k, pos=k + 1, minute=1.1 * k * (size / 250) + 0.5)
                    for f in feats:
                        row[f] = float(theta[f][h] * (group_attenuation if g else 1.0) + conv_eff[f] + r.normal(0, np.sqrt(v)) + (group_shift if g else 0.0))
                    rows.append(row)
    return pl.DataFrame(rows)
