import numpy as np
import pandas as pd

def run_ranking_models(teams, matches):
    n = len(teams)
    team_idx = {team: i for i, team in enumerate(teams)}
    A_SEC = np.zeros((n, n))
    W = np.zeros((n, n))
    wins, losses = np.zeros(n), np.zeros(n)
    pts_for, pts_against = np.zeros(n), np.zeros(n)
    games = np.zeros((n, n))

    for t1, p1, t2, p2 in matches:
        i, j = team_idx[t1], team_idx[t2]
        W[i, j] += p1; W[j, i] += p2
        games[i, j] += 1; games[j, i] += 1
        pts_for[i] += p1; pts_against[i] += p2
        pts_for[j] += p2; pts_against[j] += p1
        if p1 > p2:
            A_SEC[i, j] += 1
            wins[i] += 1; losses[j] += 1
        elif p2 > p1:
            A_SEC[j, i] += 1
            wins[j] += 1; losses[i] += 1
        else:  # Draw handling
            wins[i] += 0.5; losses[i] += 0.5
            wins[j] += 0.5; losses[j] += 0.5

    # 1. Net-Score Vector (S)
    S = pts_for - pts_against

    # 2. 3-Generation Ranking
    A_star = A_SEC + A_SEC.T + np.eye(n)
    gen3 = sum(np.linalg.matrix_power(A_star, k) @ S for k in range(4))

    # 3. Eigenvector Ranking (Score-Ratio)
    A_eig = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if W[i, j] + W[j, i] > 0:
                A_eig[i, j] = W[i, j] / (W[i, j] + W[j, i])
    eigvals, eigvecs = np.linalg.eig(A_eig)
    v = np.real(eigvecs[:, np.argmax(np.real(eigvals))])
    v = np.abs(v) / np.linalg.norm(v)

    # 4. Colley Method
    D = np.diag(np.sum(games, axis=1))
    C = 2 * np.eye(n) + (D - games)
    b = 1 + (wins - losses) / 2.0
    colley = np.linalg.solve(C, b)

    return pd.DataFrame({
        'Team': teams, 'Net-Score': S, '3-Gen': np.round(gen3, 1),
        'Eigenvector': np.round(v, 4), 'Colley': np.round(colley, 4)
    }).sort_values(by='Colley', ascending=False)

# --- C1: 2019 SEC-East ---
teams_sec = ['FL', 'GA', 'KY', 'MIZ', 'SC', 'TN', 'VAN']
matches_sec = [
    ('FL', 29, 'KY', 21), ('FL', 34, 'TN', 3), ('FL', 38, 'SC', 27),
    ('TN', 14, 'GA', 43), ('TN', 41, 'SC', 21), ('KY', 7, 'SC', 24),
    ('KY', 0, 'GA', 21), ('KY', 29, 'MIZ', 7), ('GA', 30, 'VAN', 6),
    ('GA', 17, 'SC', 21), ('MIZ', 34, 'SC', 14), ('MIZ', 14, 'VAN', 21)
]
print("=== C1: SEC-EAST 2019 ===")
print(run_ranking_models(teams_sec, matches_sec).to_string(index=False))

# --- C2: 2022 World Cup AFC Third Round Qualifiers (Group B) ---
teams_wc = ['KSA', 'JPN', 'AUS', 'OMA', 'CHN', 'VIE']
matches_wc = [
    ('JPN', 0, 'OMA', 1), ('AUS', 3, 'CHN', 0), ('KSA', 3, 'VIE', 1),
    ('VIE', 0, 'AUS', 1), ('CHN', 0, 'JPN', 1), ('OMA', 0, 'KSA', 1),
    ('KSA', 1, 'JPN', 0), ('AUS', 3, 'OMA', 1), ('CHN', 3, 'VIE', 2),
    ('JPN', 2, 'AUS', 1), ('OMA', 3, 'VIE', 1), ('KSA', 3, 'CHN', 2),
    ('AUS', 0, 'KSA', 0), ('VIE', 0, 'JPN', 1), ('CHN', 1, 'OMA', 1),
    ('VIE', 0, 'KSA', 1), ('CHN', 1, 'AUS', 1), ('OMA', 0, 'JPN', 1),
    ('AUS', 4, 'VIE', 0), ('JPN', 2, 'CHN', 0), ('KSA', 1, 'OMA', 0),
    ('JPN', 2, 'KSA', 0), ('VIE', 3, 'CHN', 1), ('OMA', 2, 'AUS', 2),
    ('AUS', 0, 'JPN', 2), ('VIE', 0, 'OMA', 1), ('CHN', 1, 'KSA', 1),
    ('JPN', 1, 'VIE', 1), ('OMA', 2, 'CHN', 0), ('KSA', 1, 'AUS', 0)
]
print("\n=== C2: 2022 WORLD CUP AFC QUALIFIERS (GROUP B) ===")
print(run_ranking_models(teams_wc, matches_wc).to_string(index=False))

# --- C3: Sensitivity Test (GA 6 - 30 VAN) ---
matches_sec_mod = [m if m != ('GA', 30, 'VAN', 6) else ('GA', 6, 'VAN', 30) for m in matches_sec]
print("\n=== C3: SENSITIVITY TEST (MODIFIED GA vs VAN) ===")
print(run_ranking_models(teams_sec, matches_sec_mod).to_string(index=False))
