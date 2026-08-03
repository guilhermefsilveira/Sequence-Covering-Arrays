"""Script to find tight upper bounds for SCAN(t,k)."""
import subprocess

# (t, k, start_N) - start searching down from these values
cases = [
    # (t, k, N_start, budget_per_try)
    (3, 9, 10, 30),    # SCAForge found 10; try harder to find 9
    (4, 7, 40, 60),    # need to find a valid SCA first, then try lower
    (4, 8, 44, 60),    # need to find a valid SCA first, then try lower
    (4, 9, 47, 60),    # need to find a valid SCA first, then try lower
]

results = {}

for t, k, N_start, budget in cases:
    print(f"\n=== t={t}, k={k} (starting at N={N_start}, budget={budget}s/try) ===")
    best_valid = None
    
    # First find any valid N (scan upward if needed)
    for N in [N_start, N_start+3, N_start+6, N_start+10]:
        r = subprocess.run(
            ['scaforge', 'construct', '--t', str(t), '--k', str(k), '--N', str(N),
             '--algorithm', 'anneal', '--seed', '42', '--budget', str(budget)],
            capture_output=True, text=True
        )
        valid = 'Valid     : True' in r.stdout
        if valid:
            best_valid = N
            print(f"  Anchor: SCA({N}; {t},{k}) -> VALID")
            break
        else:
            print(f"  Anchor: SCA({N}; {t},{k}) -> FAIL")
    
    if best_valid is None:
        print(f"  => Could not find valid SCA, skipping")
        continue
    
    # Now descend
    for N in range(best_valid - 1, best_valid - 8, -1):
        r = subprocess.run(
            ['scaforge', 'construct', '--t', str(t), '--k', str(k), '--N', str(N),
             '--algorithm', 'anneal', '--seed', '42', '--budget', str(budget)],
            capture_output=True, text=True
        )
        valid = 'Valid     : True' in r.stdout
        status = 'VALID' if valid else 'FAIL'
        print(f"  SCA({N}; {t},{k}) -> {status}")
        if valid:
            best_valid = N
        else:
            print(f"  => Best upper bound found: {best_valid}")
            results[(t,k)] = best_valid
            break
        if N == best_valid - 7:
            results[(t,k)] = best_valid
            print(f"  => Search limit reached. Best: {best_valid}")

print("\n\n=== SUMMARY ===")
for (t,k), N in sorted(results.items()):
    print(f"SCAN({t},{k}) <= {N}")
