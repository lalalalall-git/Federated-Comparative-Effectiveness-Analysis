"""Published analysis settings and read-only locations for externally supplied inputs."""
from pathlib import Path

import yaml
from crypto.lom import load_lom_parameters

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())
PARAMS, LOM_CONFIG = load_lom_parameters(ROOT / "config/lom.yaml")
PS = LOM_CONFIG["federated_propensity"]
COX_FIELDS = {"logHR": "beta", "HR": "HR", "robust_SE": "SE", "CI_lower": "CI_lower",
              "CI_upper": "CI_upper", "P_value": "P_value"}
RMST = "RMST24_ADC_minus_Chemo_months"
