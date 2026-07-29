import numpy as np
import pulp
import time
import os
import csv
from scenario_tree import generate_toy_tree, compute_wasserstein_distance
from model_builder import TransportationModelParams, build_deterministic_equivalent

def experiment_4_saa():
    print("--- Experiment 4: Repeated SAA & Out-of-Sample Evaluation ---")
    
    # 1. Generate the "True" Distribution Tree (Large N=2 tree for speed, e.g. 5x5 = 25 scenarios)
    # We use N=2 for SAA because it's standard and we'll use N=3 in the main experiment.
    print("Generating True Tree (25 scenarios)...")
    true_tree = generate_toy_tree(N=2, branching=[5, 5])
    
    # Solve DE on True Tree to get the "Wait-and-See" or True Optimal expected cost
    params = TransportationModelParams()
    model_true, y_true, *_ = build_deterministic_equivalent(true_tree, params)
    model_true.solve(pulp.GUROBI(msg=False))
    
    true_cost = pulp.value(model_true.objective)
    true_y = [int(round(y_true[k].varValue)) for k in params.K]
    print(f"True Optimal Cost: {true_cost:.2f} | True y: {true_y}")
    
    # 2. Run 5 SAA Replications (smaller trees, e.g. 2x2 = 4 scenarios)
    n_replications = 5
    saa_results = []
    
    # We will "randomize" by shifting base demands slightly using a seed
    base_demands = {1: 10.0, 2: 15.0}
    
    for seed in range(n_replications):
        np.random.seed(42 + seed)
        noise = np.random.uniform(0.8, 1.2, size=2)
        seeded_base = {1: base_demands[1] * noise[0], 2: base_demands[2] * noise[1]}
        
        saa_tree = generate_toy_tree(N=2, J=[1, 2], base_demands=seeded_base, branching=[2, 2])
        w_dist = compute_wasserstein_distance(saa_tree, true_mean=seeded_base[1])
        
        model_saa, y_saa, *_ = build_deterministic_equivalent(saa_tree, params)
        model_saa.solve(pulp.GUROBI(msg=False))
        
        if model_saa.status != pulp.LpStatusOptimal:
            continue
            
        cand_y = {k: int(round(y_saa[k].varValue)) for k in params.K}
        saa_cost = pulp.value(model_saa.objective)
        
        # 3. Out-of-Sample Evaluation on True Tree
        model_oos, y_oos, *_ = build_deterministic_equivalent(true_tree, params)
        for k in params.K:
            y_oos[k].setInitialValue(cand_y[k])
            y_oos[k].fixValue()
            
        model_oos.solve(pulp.GUROBI(msg=False))
        if model_oos.status == pulp.LpStatusOptimal:
            oos_cost = pulp.value(model_oos.objective)
            gap = (oos_cost - true_cost) / true_cost * 100 if true_cost > 0 else 0
        else:
            oos_cost = float('inf')
            gap = float('inf')
            
        saa_results.append({
            'Seed': seed,
            'y_cand': f"({cand_y[1]}, {cand_y[2]})",
            'SAA_Cost': saa_cost,
            'OOS_Cost': oos_cost,
            'Gap': gap,
            'W_Dist': w_dist
        })
        print(f"Rep {seed}: y={cand_y}, SAA Cost={saa_cost:.2f}, OOS Cost={oos_cost:.2f}, Gap={gap:.2f}%, W-Dist={w_dist:.2f}")

    # Save SAA results
    os.makedirs('computational_validation/results', exist_ok=True)
    with open('computational_validation/results/saa_evaluation.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Seed', 'y_cand', 'SAA_Cost', 'OOS_Cost', 'Gap', 'W_Dist'])
        writer.writeheader()
        writer.writerows(saa_results)

if __name__ == "__main__":
    experiment_4_saa()
