import numpy as np

def ranks(vals):
    v = np.round(vals, 9)
    return np.array([1 + int(np.sum(v > x)) for x in v])

def run_models(teams, matches):
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    A_sec, W, G = (np.zeros((n, n)) for _ in range(3))

    for t1, p1, t2, p2 in matches:
        i, j = idx[t1], idx[t2]
        W[i, j] += p1
        W[j, i] += p2
        G[i, j] += 1
        G[j, i] += 1
        if p1 > p2:
            A_sec[i, j] += 1
        elif p2 > p1:
            A_sec[j, i] += 1

    # 1. Net-Score
    net = W.sum(axis=1) - W.sum(axis=0)
    # 2. 3-Generation
    A_star = A_sec + A_sec.T + np.eye(n)
    gen3 = sum(np.linalg.matrix_power(A_star, k) @ net for k in range(4))
    # 3. Eigenvector (score-ratio)
    denom = W + W.T
    A_eig = np.divide(W, denom, out=np.zeros_like(W), where=denom > 0)
    np.fill_diagonal(A_eig, 0.0)
    vals, vecs = np.linalg.eig(A_eig)
    v = np.real(vecs[:, np.argmax(np.real(vals))])
    eig = np.abs(v) / np.linalg.norm(v)
    # 4. Colley (C = 2I + L; draws cancel in w - l)
    L = np.diag(G.sum(axis=1)) - G
    b = 1 + 0.5 * (A_sec.sum(axis=1) - A_sec.sum(axis=0))
    colley = np.linalg.solve(2 * np.eye(n) + L, b)

    scores = {"net": net, "gen3": gen3, "eig": eig, "colley": colley}
    return scores, {k: ranks(val) for k, val in scores.items()}

def show(title, teams, s, r):
    print(f"\n[{title}]")
    print(f"{'Team':<4} {'Net':>9} {'3-Gen':>10} {'Eig':>11} {'Colley':>11}")
    for i in np.argsort(-s["colley"], kind="stable"):
        print(f"{teams[i]:<4} {s['net'][i]:+4.0f} (#{r['net'][i]}) "
              f"{s['gen3'][i]:+5.0f} (#{r['gen3'][i]}) "
              f"{s['eig'][i]:6.3f} (#{r['eig'][i]}) "
              f"{s['colley'][i]:6.3f} (#{r['colley'][i]})")

# 1. 2019 SEC-East
teams_sec = ["FL", "GA", "KY", "MIZ", "SC", "TN", "VAN"]
matches_sec = [
    ("FL", 29, "KY", 21), ("FL", 34, "TN", 3), ("FL", 38, "SC", 27),
    ("TN", 14, "GA", 43), ("TN", 41, "SC", 21), ("KY", 7, "SC", 24),
    ("KY", 0, "GA", 21), ("KY", 29, "MIZ", 7), ("GA", 30, "VAN", 6),
    ("GA", 17, "SC", 21), ("MIZ", 34, "SC", 14), ("MIZ", 14, "VAN", 21),
]
s_sec, r_sec = run_models(teams_sec, matches_sec)
show("SEC-East 2019", teams_sec, s_sec, r_sec)

# 2. 2022 World Cup AFC Qualifiers (Group B)
teams_wc = ["KSA", "JPN", "AUS", "OMA", "CHN", "VIE"]
matches_wc = [
    ("JPN", 0, "OMA", 1), ("AUS", 3, "CHN", 0), ("KSA", 3, "VIE", 1),
    ("VIE", 0, "AUS", 1), ("CHN", 0, "JPN", 1), ("OMA", 0, "KSA", 1),
    ("KSA", 1, "JPN", 0), ("AUS", 3, "OMA", 1), ("CHN", 3, "VIE", 2),
    ("JPN", 2, "AUS", 1), ("OMA", 3, "VIE", 1), ("KSA", 3, "CHN", 2),
    ("AUS", 0, "KSA", 0), ("VIE", 0, "JPN", 1), ("CHN", 1, "OMA", 1),
    ("VIE", 0, "KSA", 1), ("CHN", 1, "AUS", 1), ("OMA", 0, "JPN", 1),
    ("AUS", 4, "VIE", 0), ("JPN", 2, "CHN", 0), ("KSA", 1, "OMA", 0),
    ("JPN", 2, "KSA", 0), ("VIE", 3, "CHN", 1), ("OMA", 2, "AUS", 2),
    ("AUS", 0, "JPN", 2), ("VIE", 0, "OMA", 1), ("CHN", 1, "KSA", 1),
    ("JPN", 1, "VIE", 1), ("OMA", 2, "CHN", 0), ("KSA", 1, "AUS", 0),
]
s_wc, r_wc = run_models(teams_wc, matches_wc)
show("WC 2022 AFC Group B", teams_wc, s_wc, r_wc)

# 3. Sensitivity test (VAN 30-6 GA)
matches_mod = [("GA", 6, "VAN", 30) if m == ("GA", 30, "VAN", 6) else m
               for m in matches_sec]
s_mod, r_mod = run_models(teams_sec, matches_mod)
show("Sensitivity (VAN 30-6 GA)", teams_sec, s_mod, r_mod)

l1 = {k: int(np.abs(r_sec[k] - r_mod[k]).sum()) for k in r_sec}
print("\n[L1 Rank Shift]", l1)
