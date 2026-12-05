"""Use native asynchronous copies and normal eviction for every tiered arm.

Only the CPU decision function is replaced with the workload-specific policy.
"""

from direct_backend_hbf import HBFConnector
from baseline_policies import Admission


class WorkloadConnector(HBFConnector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config["arm"] == "rancho":
            from rancho_admission import RanchoAdmission

            self.policy = RanchoAdmission(self.config)
        else:
            self.policy = Admission(self.config)
