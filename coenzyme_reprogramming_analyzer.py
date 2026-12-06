"""
Coenzyme Hydricity & Pareto-Decoupling Analyzer (Version 1.0)

Author:  Andrés Sebastián Pirolo (ORCID: 0009-0004-3899-1222)
Contact: lctrnc1@gmail.com
License: PolyForm Noncommercial License 1.0.0
         https://polyformproject.org/licenses/noncommercial/1.0.0

Notice:  Free solely for academic research, public hospitals, and non-profit entities.
         Commercial use by pharmaceutical, chemical, or biotechnology organizations
         requires a paid commercial license and written authorization from the author.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HARTREE_TO_KCAL = 627.509474
HARTREE_TO_EV = 27.211386245988
ABS_SHE_EV = 4.28


def compute_unified_thermodynamics(raw_states_csv: str) -> pd.DataFrame:
    """Compute anchor-canceled aqueous hydricity (ddG_H-), 1e- oxidation potential (E0_1e),
    Pareto decoupling residuals, and mNADH -> Lumiflavin driving forces from GPU4PySCF logs."""
    df = pd.read_csv(raw_states_csv)
    piv_b3 = df.pivot(index="id", columns="state", values="G_B3LYP_Ha")
    piv_pbe = df.pivot(index="id", columns="state", values="G_PBE_Ha")
    piv_dpi = df.pivot(index="id", columns="state", values="d_pi_A")
    piv_homo = df.pivot(index="id", columns="state", values="HOMO_B3LYP_eV")
    piv_lumo = df.pivot(index="id", columns="state", values="LUMO_B3LYP_eV")
    piv_om = df.pivot(index="id", columns="state", values="Omega_B3LYP_eV")
    meta = df[df["state"] == "Red"][["id", "series", "label"]].set_index("id")

    dG_mnah_b3 = (piv_b3.loc["MNAH", "Ox"] - piv_b3.loc["MNAH", "Red"]) * HARTREE_TO_KCAL
    dG_mnah_pbe = (piv_pbe.loc["MNAH", "Ox"] - piv_pbe.loc["MNAH", "Red"]) * HARTREE_TO_KCAL

    rows = []
    for cid in meta.index:
        ddg_b3 = (piv_b3.loc[cid, "Ox"] - piv_b3.loc[cid, "Red"]) * HARTREE_TO_KCAL - dG_mnah_b3
        ddg_pbe = (piv_pbe.loc[cid, "Ox"] - piv_pbe.loc[cid, "Red"]) * HARTREE_TO_KCAL - dG_mnah_pbe
        e1e_b3 = (piv_b3.loc[cid, "Rad"] - piv_b3.loc[cid, "Red"]) * HARTREE_TO_EV - ABS_SHE_EV
        e1e_pbe = (piv_pbe.loc[cid, "Rad"] - piv_pbe.loc[cid, "Red"]) * HARTREE_TO_EV - ABS_SHE_EV
        rows.append({
            "id": cid,
            "series": meta.loc[cid, "series"],
            "label": meta.loc[cid, "label"],
            "ddG_H_B3LYP_kcal": round(ddg_b3, 2),
            "ddG_H_PBE_kcal": round(ddg_pbe, 2),
            "E1e_B3LYP_V": round(e1e_b3, 3),
            "E1e_PBE_V": round(e1e_pbe, 3),
            "HOMO_Red_B3_eV": round(piv_homo.loc[cid, "Red"], 3),
            "LUMO_Ox_B3_eV": round(piv_lumo.loc[cid, "Ox"], 3),
            "Omega_Ox_B3_eV": round(piv_om.loc[cid, "Ox"], 3),
            "d_pi_Red_A": round(piv_dpi.loc[cid, "Red"], 2) if not np.isnan(piv_dpi.loc[cid, "Red"]) else np.nan,
            "d_pi_Ox_A": round(piv_dpi.loc[cid, "Ox"], 2) if not np.isnan(piv_dpi.loc[cid, "Ox"]) else np.nan,
        })

    res = pd.DataFrame(rows)
    lf_b3 = res.loc[res["id"] == "LF", "ddG_H_B3LYP_kcal"].values[0]
    res["dG_HT_to_LF_B3_kcal"] = (res["ddG_H_B3LYP_kcal"] - lf_b3).round(2)

    nic = res[res["series"] != "C_Flavin"]
    slope, intercept = np.polyfit(nic["ddG_H_B3LYP_kcal"], nic["E1e_B3LYP_V"], 1)
    res["E1e_residual_nic_mV"] = np.round((res["E1e_B3LYP_V"] - (slope * res["ddG_H_B3LYP_kcal"] + intercept)) * 1000.0, 1)
    return res


def predict_hydride_transfer_matrix(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return the complete donor x acceptor aqueous hydride-transfer free-energy matrix (kcal/mol)."""
    donors = summary_df[summary_df["series"] != "C_Flavin"]
    acceptors = summary_df[summary_df["series"] == "C_Flavin"]
    mat = pd.DataFrame(index=donors["id"], columns=acceptors["id"], dtype=float)
    for _, d in donors.iterrows():
        for _, a in acceptors.iterrows():
            mat.loc[d["id"], a["id"]] = round(d["ddG_H_B3LYP_kcal"] - a["ddG_H_B3LYP_kcal"], 2)
    return mat


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python coenzyme_reprogramming_analyzer.py <coenzyme_raw_states_checkpoint.csv>")
        sys.exit(0)
    out = compute_unified_thermodynamics(sys.argv[1])
    print(out.to_string(index=False))
    nic = out[out["series"] != "C_Flavin"]
    r_nic, p_nic = pearsonr(nic["ddG_H_B3LYP_kcal"], nic["E1e_B3LYP_V"])
    r_func, _ = pearsonr(out["ddG_H_B3LYP_kcal"], out["ddG_H_PBE_kcal"])
    print(f"\nNicotinamide r = {r_nic:.4f} (p = {p_nic:.2e}) | PBE vs B3LYP r = {r_func:.4f}")
