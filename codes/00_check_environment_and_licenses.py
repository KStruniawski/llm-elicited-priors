#!/usr/bin/env python3
"""Record the software environment and the license/access status of every model used in Article 3.

Writes results/00_environment/: environment.json, tabpfn_access_check.csv, license_register.csv.
Run with the project environment (.venv_ml). To enable the gated TabPFN versions, set TABPFN_TOKEN first
(see license_register.csv and ../README.md); the script then reports them as accessible.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from common import RESULTS, configure_logging, environment_info

OUT = RESULTS / "00_environment"

LICENSES = [
    # component, role, license, acceptance, where, verification
    ("TabPFN-3.5 / 3.5-Fast", "primary foundation model (planned)", "TABPFN-3-5 License v1.0 (non-commercial)", "YES, one-time, per model family", "https://platform.priorlabs.ai/account/licenses ; API key at https://platform.priorlabs.ai/account/api-keys ; set environment variable TABPFN_TOKEN (the package also offers a browser login)", "verified 17 Oct 2026 from docs.priorlabs.ai/models and how-to-access-gated-models"),
    ("TabPFN-3", "optional", "TABPFN-3 License v1.0 (non-commercial)", "YES", "same as above", "verified 17 Oct 2026"),
    ("TabPFN-2.6", "optional", "TABPFN-2.6 License v1.0 (non-commercial)", "YES", "same as above", "verified 17 Oct 2026"),
    ("TabPFN-2.5", "optional", "TABPFN-2.5 License v1.1 (non-commercial)", "YES", "same as above; model card https://huggingface.co/Prior-Labs/tabpfn_2_5", "verified 17 Oct 2026"),
    ("TabPFN-2 (open weights)", "open reference foundation model", "Prior Labs License = Apache 2.0 with additional attribution requirement (priorlabs-1-1)", "NO (downloaded without any login in this pilot)", "text: https://priorlabs.ai/tabpfn-license/ (read the attribution clause before publication)", "download verified; attribution text not read in full"),
    ("tabpfn Python package", "code", "Apache-2.0", "no", "https://github.com/PriorLabs/TabPFN", "verified from project README 17 Oct 2026"),
    ("CatBoost", "gradient boosting", "Apache-2.0", "no", "https://github.com/catboost/catboost", "verified 17 Oct 2026"),
    ("pytabkit (RealMLP, TabM)", "tabular neural networks", "Apache-2.0 (repository level)", "no", "https://github.com/dholzmueller/pytabkit", "verified 17 Oct 2026; per-model licensing not separately stated"),
    ("TabICL / TabICLv2", "independent in-context model (candidate, not used in the pilot)", "not stated on the repository page ('permissive'); weights license not stated", "check LICENSE file and Hugging Face model page", "https://github.com/soda-inria/tabicl", "NOT verified"),
    ("shap", "explanations", "MIT", "no", "https://github.com/shap/shap", "from memory, not re-verified"),
    ("shapiq", "Shapley values for TabPFN (planned)", "MIT (believed)", "no", "https://github.com/mmschlk/shapiq", "NOT verified; the repository path searched in this session returned 404"),
    ("scikit-learn, NumPy, pandas, SciPy, Matplotlib, PyTorch", "core stack", "BSD-3 / BSD-style / PSF-based", "no", "project pages", "from memory, not re-verified"),
]


def main() -> None:
    log = configure_logging(OUT, "environment_check")
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    info = environment_info()
    try:
        import torch

        info["torch_mps_available"] = bool(torch.backends.mps.is_available())
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        pass
    (OUT / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("Environment: %s", info)

    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 19))
    y = (X[:, 0] + rng.normal(size=64) > 0).astype(int)
    rows = []
    for version in ("V2", "V2_5", "V2_6", "V3", "V3_5"):
        t0 = time.time()
        try:
            model = TabPFNClassifier.create_default_for_version(getattr(ModelVersion, version)).fit(X, y)
            model.predict_proba(X[:4])
            rows.append({"version": version, "accessible": True, "seconds": round(time.time() - t0, 1), "message": ""})
        except BaseException as error:  # noqa: BLE001
            rows.append({"version": version, "accessible": False, "seconds": round(time.time() - t0, 1), "message": f"{type(error).__name__}: {str(error)[:300]}".replace("\n", " ")})
        log.info("TabPFN %s: %s", version, rows[-1]["accessible"])
    pd.DataFrame(rows).to_csv(OUT / "tabpfn_access_check.csv", index=False, encoding="utf-8")
    pd.DataFrame(LICENSES, columns=["component", "role", "license", "acceptance_required", "where", "verification_status"]).to_csv(OUT / "license_register.csv", index=False, encoding="utf-8")
    log.info("Wrote environment.json, tabpfn_access_check.csv, license_register.csv")


if __name__ == "__main__":
    main()
