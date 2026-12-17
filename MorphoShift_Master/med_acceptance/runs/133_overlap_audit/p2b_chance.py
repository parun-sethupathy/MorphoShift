"""Run 133, P2b (post hoc, erratum 1 context): chance baseline for P2 'partner at NN distance'.
For each SEA image with a SYKE index partner: the share of same-class SYKE images that sit at the
SEA image's pHash nearest-neighbour distance (ties). Its mean is the probability that a randomly
chosen same-class SYKE image would be 'at NN distance'; compare with the observed partner share."""
import json, re, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import run133 as R
sea, syk = R.F("sea"), R.F("syke")
sea["cls"], syk["cls"] = R.norm(sea["cls"]), R.norm(syk["cls"])
idx = lambda a: np.array([int(re.search(r"(\d+)\.png$", s).group(1)) for s in a])
si_all, ki_all = idx(sea["id"]), idx(syk["id"])
obs, chance, n = 0, 0.0, 0
for c in sorted(set(sea["cls"])):
    qm = np.where(sea["cls"] == c)[0]; rm = np.where(syk["cls"] == c)[0]
    part = {int(v): k for k, v in enumerate(ki_all[rm])}
    for s in range(0, len(qm), 2048):
        q = qm[s:s + 2048]
        d = np.bitwise_count(sea["H"][q][:, None] ^ syk["H"][rm][None, :])
        mn = d.min(1)
        for r, qi in enumerate(q):
            p = part.get(int(si_all[qi]))
            if p is None:
                continue
            n += 1
            obs += int(d[r, p] == mn[r])
            chance += float((d[r] == mn[r]).mean())
out = {"label": "post hoc (P2b)", "n_pairs": n, "observed_partner_at_nn_distance": round(obs / n, 4),
       "chance_random_same_class_at_nn_distance": round(chance / n, 4)}
print(json.dumps(out)); (R.HERE / "p2b_chance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
