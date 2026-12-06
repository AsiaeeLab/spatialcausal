"""Format the affected supplementary table cells directly from the archived analyses."""
from pathlib import Path
import pandas as pd
from scipy import stats


def ptex(x):
    if x >= .001:
        return f"{x:.3g}"
    mantissa, exponent = f"{x:.2e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def interval(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def span(series, digits=3):
    return rf"{series.min():+.{digits}f}\text{{--}}{series.max():+.{digits}f}"


def s8_rows(ana):
    directory = Path(ana) / "p7_ccrcc_690k_replication"
    jd = pd.read_csv(directory / "ccrcc_690k_joint_decomposition.csv")
    single = pd.read_csv(directory / "ccrcc_690k_primary_and_sensitivities.csv")
    grid = pd.read_csv(directory / "ccrcc_690k_radius_grid_3x3.csv")
    joint = jd[jd.estimator=="SpatialCausal_Buffered_DML"]
    hla = joint[(joint.displaced_reference=="endothelial") & (joint.outcome=="HLA-DR_prot")].iloc[0]
    matched = jd[(jd.estimator=="Matched_RidgeCV") & (jd.outcome=="HLA-DR_prot")].iloc[0]
    half = stats.t.ppf(.975,hla.n_clusters-1)*hla.se_state_1sd
    rows = [[r"Joint DML (endothelial ref.)","HLA-DR prot",f"{hla.beta_state_1sd:+.5f}",f"{hla.se_state_1sd:.5f}",
             interval(hla.beta_state_1sd-half,hla.beta_state_1sd+half),ptex(hla.pval_state),
             rf"Abund. ${hla.beta_abundance_1sd:+.4f}$ ($P={ptex(hla.pval_abundance)}$); matched ${matched.beta_state_1sd:+.4f}$"]]
    for name,label,extra in [("HLA-DR_prot","HLA-DR prot",None),("CXCL9_rna",r"\emph{CXCL9} RNA",None),
                             ("CXCL10_rna",r"\emph{CXCL10} RNA","IRF1_rna"),("PD-L1_prot","PD-L1 prot","CD274_rna"),
                             ("NC_BLEED_CD8A_prot","CD8A bleed","NC_BLEED_CD3E_prot")]:
        d = joint[joint.outcome==name]
        half = stats.t.ppf(.975,d.n_clusters-1)*d.se_state_1sd
        note = f"Abund. ${span(d.beta_abundance_1sd)}$"
        if extra:
            aux = joint[joint.outcome==extra]
            note += "; "+extra.replace("NC_BLEED_","").split("_")[0]+f" ${span(aux.beta_state_1sd)}$"
        rows.append(["Joint DML (all 5 refs)",label,span(d.beta_state_1sd,4),span(d.se_state_1sd,4),
                     interval((d.beta_state_1sd-half).min(),(d.beta_state_1sd+half).max()),
                     rf"\le {ptex(d.pval_state.max())}",note])
    for code,label in [("S1","Primary single-exposure"),("S2","Matched RidgeCV"),("S4","Pure RNA-only state"),
                       ("S7",r"75-µm full-ring guard"),("S9",r"Discovery annotation")]:
        d = single[single.specification.str.startswith(code+"_")].set_index("outcome")
        r = d.loc["HLA-DR_prot"]
        aux = d.loc["NC_BLEED_CD8A_prot"]
        rows.append([f"{code}: {label}","HLA-DR prot",f"{r.slope_1sd:+.4f}",f"{r.se:.4f}",
                     interval(r.ci_low,r.ci_high),ptex(r.pval),
                     rf"n={int(r.n_receivers):,}; CD8A ${aux.slope_1sd:+.4f}$ ($P={ptex(aux.pval)}$)"])
    for guard,label in [("all_eligible","All eligible"),("complete_outer_ring_interior","Full-radius interior")]:
        d = grid[(grid.boundary_guard==guard)&(grid.outcome=="HLA-DR_prot")]
        cd3 = grid[(grid.boundary_guard==guard)&(grid.outcome=="NC_BLEED_CD3E_prot")]
        rows.append([r"$3\times3$ grid: "+label,"HLA-DR prot",span(d.slope_1sd),span(d.se),
                     interval(d.ci_low.min(),d.ci_high.max()),rf"\le {ptex(d.pval.max())}",
                     rf"{(d.slope_1sd>0).sum()}/9 positive; CD3E: {(cd3.pval<.05).sum()}/9 at $P<0.05$"])
    # In multi-fit rows the CI column is the envelope, from the lowest lower to highest upper bound.
    formatted = []
    for a,b,beta,se,ci,p,note in rows:
        formatted.append(" & ".join([a.replace("75-µm",r"$75\,\mu$m"),b]+[f"${v}$" for v in [beta,se,ci,p]]+[note])+r" \\")
    return formatted
