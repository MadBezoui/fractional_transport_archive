import pandas as pd
import numpy as np

class Node:
    def __init__(self, node_id, t, parent=None, prob_cond=1.0, demand=None):
        self.node_id = node_id
        self.t = t
        self.parent = parent
        self.children = []
        self.prob_cond = prob_cond
        self.demand = demand or {}  # dict mapping customer j to demand float
        
        if parent is not None:
            parent.children.append(self)
            
    def get_path_to_root(self):
        path = [self]
        curr = self.parent
        while curr is not None:
            path.append(curr)
            curr = curr.parent
        return path[::-1]

class ScenarioTree:
    def __init__(self, root):
        self.root = root
        self.nodes = []
        self.leaves = []
        self.scenarios = []  # List of dicts, each representing a scenario path
        self._build_node_lists(root)
        self._build_scenarios()
        
    def _build_node_lists(self, node):
        self.nodes.append(node)
        if not node.children:
            self.leaves.append(node)
        for child in node.children:
            self._build_node_lists(child)
            
    def _build_scenarios(self):
        for idx, leaf in enumerate(self.leaves):
            path = leaf.get_path_to_root()
            prob = np.prod([n.prob_cond for n in path])
            self.scenarios.append({
                'omega': idx,
                'path': path,
                'prob': prob
            })

def generate_toy_tree(N=2, J=[1, 2], base_demands={1: 10.0, 2: 15.0}, branching=None):
    """
    Generates a deterministic toy scenario tree.
    N: number of periods
    J: list of customers
    base_demands: base demand for each customer
    branching: list of branching factors per period (e.g., [3, 2, 2])
    Returns a ScenarioTree object.
    """
    if branching is None:
        branching = [2] * N
        
    node_counter = 0
    root = Node(node_id=node_counter, t=0, demand={j: base_demands[j] for j in J})
    node_counter += 1
    
    current_level = [root]
    
    for t in range(1, N + 1):
        next_level = []
        b = branching[t-1] if t-1 < len(branching) else 2
        for parent in current_level:
            for i in range(b):
                # Spread demand around base based on branch index
                # e.g., if b=3: 0.5, 1.0, 1.5
                factor = 0.5 + (i / max(1, b - 1)) if b > 1 else 1.0
                d_node = {j: parent.demand[j] * factor for j in J}
                prob = 1.0 / b
                n_node = Node(node_id=node_counter, t=t, parent=parent, prob_cond=prob, demand=d_node)
                node_counter += 1
                next_level.append(n_node)
        current_level = next_level
        
    root.demand = {}
    return ScenarioTree(root)

def compute_wasserstein_distance(tree, true_mean=12.5, true_std=5.0):
    """
    Simple 1D Wasserstein distance proxy between the tree's terminal demand distribution 
    and a continuous uniform/normal distribution for reporting tree-reduction error.
    """
    # Get terminal demands for customer 1
    demands = [sc['path'][-1].demand[1] for sc in tree.scenarios]
    probs = [sc['prob'] for sc in tree.scenarios]
    
    # Sort for CDF
    sorted_indices = np.argsort(demands)
    demands = np.array(demands)[sorted_indices]
    probs = np.array(probs)[sorted_indices]
    
    cdf_tree = np.cumsum(probs)
    
    # True distribution (normal approx)
    x = np.linspace(min(demands)-10, max(demands)+10, 100)
    from scipy.stats import norm
    cdf_true = norm.cdf(x, loc=true_mean, scale=true_std)
    
    # 1D Wasserstein distance is integral of absolute difference of CDFs
    # Interpolate tree CDF onto x
    tree_cdf_interp = np.interp(x, demands, cdf_tree, left=0, right=1)
    w_dist = np.trapz(np.abs(tree_cdf_interp - cdf_true), x)
    return w_dist

if __name__ == "__main__":
    tree = generate_toy_tree(N=3)
    print(f"Total nodes: {len(tree.nodes)}")
    print(f"Total scenarios: {len(tree.scenarios)}")
    for s in tree.scenarios:
        print(f"Scenario {s['omega']} (prob {s['prob']:.3f}): Nodes {[n.node_id for n in s['path']]}")
