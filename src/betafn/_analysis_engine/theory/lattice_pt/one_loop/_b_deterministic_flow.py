# DeterministicFlowB ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/deterministic_flow_B.py, 2026-10-31; flow_from_section (A) builds
# it from an artifact 'flow' section of schema 'B-deterministic-flow/1'. Derivations: B's DETERMINISTIC_FLOW_ASSEMBLY.md.
"""Complete deterministic flow/observable sector (agent B) from disjoint physical components: joint cubic flow, action
cubic (A's raw-minus-coarea inner sources), static endpoint, observable and contact quartics. Every component is a raw
t^2-energy evaluator; one common IV tree normalizes the sum. The gauge self-energy insertion and the fermions are
separate artifact sections."""
from functools import lru_cache
import numpy as np
from ._b_action import action_component
from ._b_geometric_tree import GeometricTree
from ._b_joint import evaluator as joint_component
from ._b_quartic import ProfileMeasure, contract
from ._b_static_endpoint import DensityOuterControlledEndpoint


class DeterministicFlowB:
    def __init__(self, joint, action, static_endpoint, quartic_profiles, tree):
        self.joint = joint
        self.action = action
        self.static_endpoint = static_endpoint
        self.quartic_profiles = quartic_profiles
        self.tree = tree

    @lru_cache(maxsize=1024)
    def components(self, t):
        observable, contact = contract(self.quartic_profiles.evaluate(t), t)
        return dict(joint_flow=self.joint.scaled_energy(t),
                    action_cubic=self.action.scaled_energy(t),
                    static_endpoint=self.static_endpoint.scaled_energy(t),
                    observable_quartic=observable, contact_quartic=contact)

    @lru_cache(maxsize=1024)
    def scaled_energy(self, t):
        value = np.sum(list(self.components(t).values()), axis=0)
        value.flags.writeable = False
        return value

    @lru_cache(maxsize=1024)
    def evaluate(self, t):
        energy, beta = self.scaled_energy(t)
        denominator, tree_log_derivative = self.tree.scaled(t)
        value = np.array((energy/denominator,
                          (beta-tree_log_derivative*energy)/denominator))
        value.flags.writeable = False
        return value


def flow_from_section(f, tree):
    """f: {'schema': 'B-deterministic-flow/1', 'joint': joint package, 'joint_controlled': bool, 'action': action package,
    'action_controlled': bool, 'static_endpoint': static package, 'static_variant': str, 'quartic': {'UV', 'IR'}}."""
    if f.get('schema') != 'B-deterministic-flow/1':
        raise ValueError('Unsupported deterministic flow section')
    return DeterministicFlowB(joint_component(f['joint'], f['joint_controlled']),
                              action_component(f['action'], f['action_controlled']),
                              DensityOuterControlledEndpoint(f['static_endpoint'], f.get('static_variant', 'central')),
                              ProfileMeasure(f['quartic']['UV'], f['quartic']['IR']),
                              tree if isinstance(tree, GeometricTree) else GeometricTree(tree))
