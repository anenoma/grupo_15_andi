"""
Análises das Questões 2–14 da Prova AEDI — Grupo 15
Semente do gerador: 202615
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).parent
DADOS = ROOT / "dados"
SAIDA = ROOT / "saida_analise"
SAIDA.mkdir(exist_ok=True)

SAZONALIDADE = {
    1: 0.90, 2: 0.85, 3: 1.10, 4: 1.10,
    5: 1.00, 6: 0.95, 7: 0.90, 8: 0.95,
    9: 1.00, 10: 1.05, 11: 1.15, 12: 1.05,
}
TIPOS_PROB = {
    "Phishing": 0.35,
    "Força bruta": 0.20,
    "Malware": 0.15,
    "Exploração de vulnerabilidade": 0.15,
    "DDoS": 0.10,
    "Ransomware": 0.05,
}
ALPHA = 0.05
Z95 = stats.norm.ppf(0.975)

out_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    out_lines.append(msg)


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".")
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def lambda_trim(row, q):
    return (
        8
        + 0.50 * row.servicos
        - 0.08 * row.patch
        - 0.20 * row.treino
        - 1.40 * row.soc
        + 0.15 * q
    )


def lambda_ut(row, t):
    q = math.ceil(t / 3)
    mes = ((t - 1) % 12) + 1
    c_t = 1.8 if t == 28 else 1.0
    return (lambda_trim(row, q) / 3.0) * SAZONALIDADE[mes] * c_t


def main():
    un = pd.read_csv(DADOS / "unidades.csv")
    atk = pd.read_csv(DADOS / "ataques.csv")
    prd = pd.read_csv(DADOS / "perdas.csv")
    painel = pd.read_csv(DADOS / "painel_trimestral.csv")
    serie = pd.read_csv(DADOS / "serie_mensal.csv")

    atk["data"] = pd.to_datetime(atk["data"])
    prd["data"] = pd.to_datetime(prd["data"])
    atk = atk.merge(un, on="unidade", how="left")
    prd = prd.merge(un[["unidade", "soc", "treino", "patch", "servicos"]], on="unidade", how="left")

    n_atk = len(atk)
    n_prd = len(prd)
    log("=== BASES ===")
    log(f"unidades={len(un)} ataques={n_atk} perdas={n_prd} painel={len(painel)} serie={len(serie)}")
    log(f"perda total 36m = {fmt(prd.perda_rs.sum(), 2)}")
    log(f"taxa materializacao = {fmt(n_prd / n_atk, 4)}")

    # ---------- Q2 ----------
    log("\n========== QUESTAO 2 ==========")
    meses = pd.MultiIndex.from_product(
        [un.unidade, range(1, 37)], names=["unidade", "t"]
    ).to_frame(index=False)
    atk["t"] = (atk["ano"] - 2023) * 12 + atk["mes"]
    obs_ut = atk.groupby(["unidade", "t"]).size().rename("n").reset_index()
    meses = meses.merge(obs_ut, on=["unidade", "t"], how="left")
    meses["n"] = meses["n"].fillna(0).astype(int)
    meses = meses.merge(un, on="unidade")
    meses["lambda"] = [lambda_ut(r, int(r.t)) for r in meses.itertuples()]

    q2a = (
        meses.groupby("unidade", as_index=False)
        .agg(media_obs=("n", "mean"), media_teo=("lambda", "mean"), var_obs=("n", "var"))
    )
    q2a["diff"] = q2a["media_obs"] - q2a["media_teo"]
    log("Q2-a media mensal observada vs teorica por unidade:")
    log(q2a.round(4).to_string(index=False))
    log(f"MAE={fmt(q2a['diff'].abs().mean(), 4)}  bias medio={fmt(q2a['diff'].mean(), 4)}")

    sem_soc = un.loc[un.soc == 0, "unidade"]
    log("\nQ2-b Poisson (var ~ media) unidades sem SOC:")
    for u in sem_soc:
        sub = meses.loc[meses.unidade == u, "n"]
        log(f"  {u}: media={fmt(sub.mean(), 3)} var={fmt(sub.var(), 3)} razao var/media={fmt(sub.var()/sub.mean(), 3)}")
    all_n = meses["n"]
    log(f"TODAS unidades-mes: media={fmt(all_n.mean(), 3)} var={fmt(all_n.var(), 3)} razao={fmt(all_n.var()/all_n.mean(), 3)}")
    # homogeneidade: media das variancias vs variancia da mistura
    within = meses.groupby("unidade")["n"].var().mean()
    log(f"media das variancias intra-unidade={fmt(within, 3)}")

    log("\nQ2-c tipos e materializacao:")
    freq = atk["tipo"].value_counts(normalize=True)
    for tipo, p in TIPOS_PROB.items():
        fo = freq.get(tipo, 0)
        se = math.sqrt(p * (1 - p) / n_atk)
        log(f"  {tipo}: obs={fmt(fo, 4)} prog={fmt(p, 2)} diff={fmt(fo-p, 4)} se={fmt(se, 4)} z={fmt((fo-p)/se, 2)}")
    # p_i medio teorico
    logit = (
        -2.8
        + 0.45 * atk.cvss
        + 0.06 * atk.tempo_deteccao_h
        - 0.80 * atk.soc
        - 0.08 * atk.treino
        + 0.50 * atk.fora_expediente
    )
    p_i = 1 / (1 + np.exp(-logit))
    p_bar = p_i.mean()
    p_hat = atk.materializou.mean()
    se_mat = math.sqrt(p_bar * (1 - p_bar) / n_atk)
    log(f"materializacao: obs={fmt(p_hat, 4)} media p_i={fmt(p_bar, 4)} diff={fmt(p_hat-p_bar, 4)} se={fmt(se_mat, 4)}")

    # ---------- Q3 ----------
    log("\n========== QUESTAO 3 ==========")
    log("Q3-b frequencia tipos:")
    tab_tipo = atk["tipo"].value_counts().rename("abs").to_frame()
    tab_tipo["rel"] = tab_tipo["abs"] / n_atk
    tab_tipo["acum"] = tab_tipo["rel"].cumsum()
    log(tab_tipo.round(4).to_string())
    k = int(np.ceil(1 + np.log2(n_prd)))  # Sturges
    log(f"Sturges k={k} n_perdas={n_prd}")
    classes = pd.cut(prd.perda_rs, bins=k)
    tab_cls = classes.value_counts().sort_index().rename("abs").to_frame()
    tab_cls["rel"] = tab_cls["abs"] / n_prd
    tab_cls["acum"] = tab_cls["rel"].cumsum()
    log(tab_cls.round(4).to_string())

    def moda_aprox(s):
        # classe modal continua: valor mais frequente via kde/bins
        return s.mode().iloc[0] if len(s.mode()) else np.nan

    log("\nQ3-c media/mediana/moda perda:")
    def resumo_perda(s, nome):
        log(
            f"  {nome}: n={len(s)} media={fmt(s.mean(), 2)} mediana={fmt(s.median(), 2)} "
            f"moda~{fmt(s.mode().iloc[0], 2) if len(s.mode()) else 'NA'}"
        )
    resumo_perda(prd.perda_rs, "GERAL")
    for tipo, s in prd.groupby("tipo")["perda_rs"]:
        resumo_perda(s, tipo)

    # ---------- Q4 ----------
    log("\n========== QUESTAO 4 ==========")
    rows = []
    for tipo, s in prd.groupby("tipo")["perda_rs"]:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        rows.append({
            "tipo": tipo, "n": len(s), "dp": s.std(ddof=1), "cv": s.std(ddof=1) / s.mean(),
            "aiq": iqr, "outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
        })
    q4a = pd.DataFrame(rows).sort_values("cv", ascending=False)
    log(q4a.round(4).to_string(index=False))
    log(f"mais arriscado relativo (CV max): {q4a.iloc[0]['tipo']}")

    for nome, s in [("perda", prd.perda_rs), ("ln_perda", np.log(prd.perda_rs))]:
        log(
            f"Q4-c {nome}: assimetria={fmt(s.skew(), 4)} curtose_exc={fmt(s.kurtosis(), 4)} "
            f"(pandas Fisher)"
        )

    cols = ["n_ataques", "perda_total", "servicos", "patch", "treino", "soc"]
    log("\nQ4-d covariancia:")
    log(painel[cols].cov().round(4).to_string())
    log("correlacao:")
    log(painel[cols].corr().round(4).to_string())

    var95 = serie.perda_total.quantile(0.95, interpolation="linear")
    log(f"\nQ4-e VaR historico 95% perda mensal ANDI = {fmt(var95, 2)}")
    log(f"max mensal={fmt(serie.perda_total.max(), 2)}  n=36")

    # ---------- Q5 ----------
    log("\n========== QUESTAO 5 ==========")
    ct = pd.crosstab(atk.tipo, atk.materializou, margins=True)
    log("contingencia tipo x materializou:")
    log(ct.to_string())
    p_conj = pd.crosstab(atk.tipo, atk.materializou, normalize="all")
    log("conjuntas:")
    log(p_conj.round(4).to_string())
    rans = atk[atk.tipo == "Ransomware"]
    p_mat_rans = rans.materializou.mean()
    p_rans_mat = (atk.tipo == "Ransomware")[atk.materializou == 1].mean()
    log(f"P(mat|rans)={fmt(p_mat_rans, 4)}  P(rans|mat)={fmt(p_rans_mat, 4)}")

    A = atk.soc == 1
    B = atk.materializou == 1
    pA, pB, pAB = A.mean(), B.mean(), (A & B).mean()
    log(f"Q5-b P(SOC)={fmt(pA, 4)} P(mat)={fmt(pB, 4)} P(SOC e mat)={fmt(pAB, 4)} P(A)P(B)={fmt(pA*pB, 4)}")
    log(f"diff={fmt(pAB - pA * pB, 4)}")

    alarme = atk.cvss >= 7
    sens = ((alarme) & (atk.materializou == 1)).sum() / (atk.materializou == 1).sum()
    espec = ((~alarme) & (atk.materializou == 0)).sum() / (atk.materializou == 0).sum()
    prev = atk.materializou.mean()
    # Bayes
    p_alarme = alarme.mean()
    p_mat_alarme_bayes = (sens * prev) / (sens * prev + (1 - espec) * (1 - prev))
    p_mat_alarme_dir = atk.loc[alarme, "materializou"].mean()
    log(f"Q5-c sens={fmt(sens, 4)} espec={fmt(espec, 4)} prev={fmt(prev, 4)}")
    log(f"P(mat|alarme) Bayes={fmt(p_mat_alarme_bayes, 4)} direto={fmt(p_mat_alarme_dir, 4)}")
    prev2 = prev / 2
    vpp2 = (sens * prev2) / (sens * prev2 + (1 - espec) * (1 - prev2))
    log(f"VPP se prev/2: {fmt(vpp2, 4)}")

    # ---------- Q6 ----------
    log("\n========== QUESTAO 6 ==========")
    u_escolhida = "U01"  # sem SOC
    n_u = meses.loc[meses.unidade == u_escolhida, "n"]
    lam = n_u.mean()
    p_teo = 1 - stats.poisson.cdf(5, lam)
    p_emp = (n_u >= 6).mean()
    log(f"Q6-a {u_escolhida} lambda_obs={fmt(lam, 4)} P(N>=6) teo={fmt(p_teo, 4)} emp={fmt(p_emp, 4)} n_meses={len(n_u)}")

    sub_exp = atk[(atk.soc == 1) & (atk.fora_expediente == 0)]
    # theta teorico = 4
    p_teo_t = math.exp(-8 / 4)  # P(T>8)=e^{-8/theta}
    p_emp_t = (sub_exp.tempo_deteccao_h > 8).mean()
    log(f"Q6-b n={len(sub_exp)} P(T>8) teo={fmt(p_teo_t, 4)} emp={fmt(p_emp_t, 4)} media T={fmt(sub_exp.tempo_deteccao_h.mean(), 3)}")

    def qq_extremos(tipo):
        s = np.log(prd.loc[prd.tipo == tipo, "perda_rs"])
        z = (s - s.mean()) / s.std(ddof=1)
        mx = prd.loc[prd.tipo == tipo, "perda_rs"].max()
        zmax = (np.log(mx) - s.mean()) / s.std(ddof=1)
        sw = stats.shapiro(s) if len(s) <= 5000 else (np.nan, np.nan)
        log(f"Q6-c {tipo}: n={len(s)} maior_perda={fmt(mx, 2)} Z_ln={fmt(zmax, 3)} shapiro_p={fmt(sw[1], 4)}")
        return zmax
    qq_extremos("Ransomware")
    qq_extremos("Phishing")

    # ---------- Q7 ----------
    log("\n========== QUESTAO 7 ==========")
    def ic_media(s, nome, theta_prog=None):
        n = len(s)
        m, sd = s.mean(), s.std(ddof=1)
        se = sd / math.sqrt(n)
        lo, hi = m - Z95 * se, m + Z95 * se
        log(f"  {nome}: n={n} media={fmt(m, 3)} IC95=[{fmt(lo, 3)}; {fmt(hi, 3)}] prog={theta_prog}")
        return lo, hi, m
    ic_media(atk.loc[atk.soc == 1, "tempo_deteccao_h"], "com SOC", 4)
    ic_media(atk.loc[atk.soc == 0, "tempo_deteccao_h"], "sem SOC", 12)
    # media teorica com fora_expediente: theta * (0.65*1 + 0.35*1.5) = theta * 1.175
    log(f"  media teorica com mistura fora: SOC {fmt(4*1.175, 3)} sem SOC {fmt(12*1.175, 3)}")

    p = atk.materializou.mean()
    n = n_atk
    se_p = math.sqrt(p * (1 - p) / n)
    log(f"Q7-b p={fmt(p, 4)} IC95=[{fmt(p-Z95*se_p, 4)}; {fmt(p+Z95*se_p, 4)}]")
    # n = z^2 p(1-p)/E^2
    E = 0.02
    n_need = math.ceil((Z95 ** 2) * p * (1 - p) / E ** 2)
    n_need_cons = math.ceil((Z95 ** 2) * 0.25 / E ** 2)
    log(f"  n para E=0,02 com p_hat: {n_need}  conservador p=0,5: {n_need_cons}")

    rng_tcl = np.random.default_rng(202615)
    perda_arr = prd.perda_rs.to_numpy()
    sigma = perda_arr.std(ddof=1)
    log("Q7-c TCL:")
    for n_s in (5, 30, 100):
        medias = np.array([rng_tcl.choice(perda_arr, size=n_s, replace=True).mean() for _ in range(2000)])
        log(
            f"  n={n_s}: media_das_medias={fmt(medias.mean(), 2)} dp_medias={fmt(medias.std(ddof=1), 2)} "
            f"sigma/sqrt(n)={fmt(sigma/math.sqrt(n_s), 2)} skew={fmt(pd.Series(medias).skew(), 3)}"
        )
    log(f"  perda: skew={fmt(prd.perda_rs.skew(), 3)}  por isso n=30 pode nao bastar")

    # ---------- Q8 ----------
    log("\n========== QUESTAO 8 ==========")
    # a) H0: mu <= 4 vs H1: mu > 4  (contrato: no maximo 4h) — testa a afirmacao
    # A afirmacao e mu <= 4. Teste unilateral a direita.
    s_soc = atk.loc[atk.soc == 1, "tempo_deteccao_h"]
    n = len(s_soc)
    m = s_soc.mean()
    se = s_soc.std(ddof=1) / math.sqrt(n)
    tstat = (m - 4) / se
    pval = 1 - stats.t.cdf(tstat, n - 1)
    log(f"Q8-a H0: mu<=4  n={n} media={fmt(m, 3)} t={fmt(tstat, 3)} gl={n-1} p={fmt(pval, 6)}")
    log(f"  rejeita H0 em 5%? {pval < 0.05}")

    # b) H0: p <= 0.40 vs H1: p > 0.40
    p = atk.materializou.mean()
    n = n_atk
    z = (p - 0.40) / math.sqrt(0.40 * 0.60 / n)
    pval_p = 1 - stats.norm.cdf(z)
    log(f"Q8-b H0: p<=0.40  p_hat={fmt(p, 4)} z={fmt(z, 3)} p={fmt(pval_p, 6)} rejeita={pval_p<0.05}")

    # d) Kupiec
    # perda mensal por unidade 2023-2024
    prd["ano"] = prd["data"].dt.year
    prd["mes"] = prd["data"].dt.month
    grade_um = pd.MultiIndex.from_product(
        [un.unidade, [2023, 2024, 2025], range(1, 13)],
        names=["unidade", "ano", "mes"],
    ).to_frame(index=False)
    agg_um = prd.groupby(["unidade", "ano", "mes"])["perda_rs"].sum().rename("perda").reset_index()
    um = grade_um.merge(agg_um, on=["unidade", "ano", "mes"], how="left")
    um["perda"] = um["perda"].fillna(0.0)
    treino_um = um[um.ano.isin([2023, 2024])]
    teste_um = um[um.ano == 2025]
    var_u = treino_um.perda.quantile(0.95)
    x_exc = (teste_um.perda > var_u).sum()
    n_test = len(teste_um)
    phat = x_exc / n_test
    p0 = 0.05
    # Kupiec LR
    if x_exc == 0:
        lr = 2 * (n_test * math.log(1 - phat + 1e-15) - n_test * math.log(1 - p0))
    else:
        lr = 2 * (
            x_exc * math.log(phat / p0) + (n_test - x_exc) * math.log((1 - phat) / (1 - p0))
        )
    p_kupiec = 1 - stats.chi2.cdf(lr, 1)
    log(f"Q8-d VaR95 treino={fmt(var_u, 2)} n_treino={len(treino_um)} excedencias 2025={x_exc}/{n_test} ({fmt(phat, 4)})")
    log(f"  Kupiec LR={fmt(lr, 3)} p={fmt(p_kupiec, 6)} rejeita={p_kupiec<0.05}")

    # ---------- Q9 ----------
    log("\n========== QUESTAO 9 ==========")
    x = prd.tempo_deteccao_h
    y = prd.perda_rs
    yln = np.log(y)
    r_niv = np.corrcoef(x, y)[0, 1]
    r_ln = np.corrcoef(x, yln)[0, 1]

    def test_rho(r, n, nome):
        t = r * math.sqrt((n - 2) / (1 - r ** 2))
        p = 2 * (1 - stats.t.cdf(abs(t), n - 2))
        log(f"  {nome}: r={fmt(r, 4)} t={fmt(t, 3)} p={fmt(p, 6)}")
    log(f"Q9-a n={len(prd)}")
    test_rho(r_niv, len(prd), "perda vs tempo")
    test_rho(r_ln, len(prd), "ln(perda) vs tempo")

    X = sm.add_constant(prd[["tempo_deteccao_h"]])
    mod9 = sm.OLS(yln, X).fit()
    log(mod9.summary().as_text())
    b1 = mod9.params["tempo_deteccao_h"]
    log(f"Q9-b beta1={fmt(b1, 5)}  ~ {fmt((math.exp(b1)-1)*100, 3)}% por hora (exato) ou {fmt(b1*100, 3)}% aprox")
    log(f"Q9-c R2={fmt(mod9.rsquared, 4)} se={fmt(mod9.mse_resid**0.5, 4)}")

    # ---------- Q10 ----------
    log("\n========== QUESTAO 10 ==========")
    n9 = int(mod9.nobs)
    sqreg = float(mod9.ess)
    sqres = float(mod9.ssr)
    sqt = float(mod9.centered_tss)
    gl_reg, gl_res = 1, n9 - 2
    qmreg, qmres = sqreg / gl_reg, sqres / gl_res
    f_anova = qmreg / qmres
    log(
        f"ANOVA: SQReg={fmt(sqreg, 4)} gl={gl_reg} QM={fmt(qmreg, 4)} | "
        f"SQRes={fmt(sqres, 4)} gl={gl_res} QM={fmt(qmres, 4)} | SQT={fmt(sqt, 4)} F={fmt(f_anova, 4)}"
    )
    t_b1 = mod9.tvalues["tempo_deteccao_h"]
    log(f"t^2={fmt(t_b1**2, 4)} F={fmt(mod9.fvalue, 4)}")
    ci = mod9.conf_int().loc["tempo_deteccao_h"]
    log(f"Q10-b IC95 beta1=[{fmt(ci[0], 5)}; {fmt(ci[1], 5)}] contem 0,02? {ci[0] <= 0.02 <= ci[1]}")

    pred_mean = mod9.get_prediction(pd.DataFrame({"const": [1], "tempo_deteccao_h": [24]}))
    sf = pred_mean.summary_frame(alpha=0.05)
    log("Q10-c tempo=24h:")
    log(str(sf))
    log(f"  IC media R$ [{fmt(math.exp(sf.mean_ci_lower.iloc[0]), 2)}; {fmt(math.exp(sf.mean_ci_upper.iloc[0]), 2)}]")
    log(f"  IP indiv R$ [{fmt(math.exp(sf.obs_ci_lower.iloc[0]), 2)}; {fmt(math.exp(sf.obs_ci_upper.iloc[0]), 2)}]")
    log(f"  ponto R$ {fmt(math.exp(sf['mean'].iloc[0]), 2)}")

    dummies = pd.get_dummies(prd["tipo"], drop_first=True, prefix="tipo").astype(float)
    Xd = sm.add_constant(pd.concat([prd[["tempo_deteccao_h"]].astype(float), dummies], axis=1))
    mod10d = sm.OLS(yln.astype(float), Xd).fit()
    log("Q10-d com dummies tipo:")
    log(mod10d.summary().as_text())
    ci_d = mod10d.conf_int().loc["tempo_deteccao_h"]
    log(f"  R2={fmt(mod10d.rsquared, 4)} IC beta1=[{fmt(ci_d[0], 5)}; {fmt(ci_d[1], 5)}]")

    # ---------- Q11 ----------
    log("\n========== QUESTAO 11 ==========")
    mod11 = smf.ols(
        "n_ataques ~ servicos + patch + treino + soc + trimestre", data=painel
    ).fit()
    log(mod11.summary().as_text())
    verdade = {"servicos": 0.50, "patch": -0.08, "treino": -0.20, "soc": -1.40, "trimestre": 0.15}
    ci11 = mod11.conf_int()
    contem = 0
    for k, v in verdade.items():
        lo, hi = ci11.loc[k]
        ok = lo <= v <= hi
        contem += int(ok)
        log(f"  {k}: est={fmt(mod11.params[k], 4)} IC=[{fmt(lo, 4)}; {fmt(hi, 4)}] verdadeiro={v} contem={ok}")
    log(f"Q11-c ICs que contem verdadeiro: {contem}/5")

    painel2 = painel.copy()
    painel2["qano"] = ((painel2["trimestre"] - 1) % 4) + 1
    painel2["campanha"] = (painel2["trimestre"] == 10).astype(int)  # t=28 em Q10
    mod11d = smf.ols(
        "n_ataques ~ servicos + patch + treino + soc + trimestre + C(qano) + campanha",
        data=painel2,
    ).fit()
    log("Q11-d com dummies trimestre do ano e campanha:")
    log(mod11d.summary().as_text())
    log(f"  R2 simples={fmt(mod11.rsquared, 4)} R2 ampliado={fmt(mod11d.rsquared, 4)}")

    # VIF modelo a
    Xv = sm.add_constant(painel[["servicos", "patch", "treino", "soc", "trimestre"]])
    vif = pd.DataFrame({
        "var": Xv.columns,
        "VIF": [variance_inflation_factor(Xv.values, i) for i in range(Xv.shape[1])],
    })
    log("Q11-e VIF:")
    log(vif.round(3).to_string(index=False))
    resid = mod11.resid
    fitted = mod11.fittedvalues
    log(f"  corr |resid| vs fitted={fmt(np.corrcoef(np.abs(resid), fitted)[0,1], 4)}")
    log(f"  shapiro resid p={fmt(stats.shapiro(resid.sample(min(len(resid), 500), random_state=15))[1], 4)}")

    rng_noise = np.random.default_rng(202615)
    painel2["ano_aprox"] = 2023 + (painel2["trimestre"] - 1) // 4
    # trimestre 1-4 = 2023, 5-8=2024, 9-12=2025
    tr = painel2[painel2.trimestre <= 8].copy()
    te = painel2[painel2.trimestre >= 9].copy()
    for i in range(5):
        tr[f"noise{i}"] = rng_noise.normal(size=len(tr))
        te[f"noise{i}"] = rng_noise.normal(size=len(te))
    formula_base = "n_ataques ~ servicos + patch + treino + soc + trimestre"
    formula_n = formula_base + " + " + " + ".join(f"noise{i}" for i in range(5))
    m_base = smf.ols(formula_base, data=tr).fit()
    m_n = smf.ols(formula_n, data=tr).fit()

    def rmse(model, df):
        pred = model.predict(df)
        return np.sqrt(np.mean((df.n_ataques - pred) ** 2))

    log("Q11-f sobreajuste:")
    log(f"  base R2 treino={fmt(m_base.rsquared, 4)} RMSE teste={fmt(rmse(m_base, te), 4)}")
    log(f"  ruido R2 treino={fmt(m_n.rsquared, 4)} RMSE teste={fmt(rmse(m_n, te), 4)}")

    # ---------- Q12 ----------
    log("\n========== QUESTAO 12 ==========")
    serie = serie.copy()
    serie["t"] = np.arange(1, 37)
    serie["mm3"] = serie.n_ataques.rolling(3, min_periods=1).mean()
    serie["mm12"] = serie.n_ataques.rolling(12, min_periods=1).mean()
    ses = SimpleExpSmoothing(serie.n_ataques.astype(float), initialization_method="estimated").fit()
    serie["ses"] = ses.fittedvalues
    log("Q12-a n_ataques, MM3, MM12, SES (amostra):")
    log(serie[["mes_ref", "n_ataques", "mm3", "mm12", "ses"]].round(2).to_string(index=False))
    log(f"  SES alpha={fmt(ses.params['smoothing_level'], 4)}")

    ts = serie.set_index(pd.period_range("2023-01", periods=36, freq="M")).n_ataques.astype(float)
    dec_mul = seasonal_decompose(ts.to_timestamp(), model="multiplicative", period=12)
    seas = dec_mul.seasonal.groupby(dec_mul.seasonal.index.month).mean()
    log("Q12-b indices sazonais (mult) vs programados:")
    for m in range(1, 13):
        log(f"  mes {m:02d}: est={fmt(seas.loc[m], 3)} S_m={fmt(SAZONALIDADE[m], 2)} diff={fmt(seas.loc[m]-SAZONALIDADE[m], 3)}")

    acf_vals = sm.tsa.acf(serie.n_ataques, nlags=12, fft=False)
    log("Q12-c ACF:")
    for i, a in enumerate(acf_vals):
        log(f"  lag {i}: {fmt(a, 4)}")

    # previsao 2026: Holt-Winters multiplicativo
    hw = sm.tsa.ExponentialSmoothing(
        ts.to_timestamp(), trend="add", seasonal="mul", seasonal_periods=12
    ).fit()
    fc = hw.forecast(12)
    resid_hw = hw.resid
    sigma_r = resid_hw.std(ddof=1)
    log("Q12-d previsao 2026:")
    log(str(fc.round(2)))
    log(f"  banda ~ 3sigma residuos={fmt(3*sigma_r, 2)}")
    anom = (resid_hw.abs() > 3 * sigma_r)
    log(f"  meses |resid|>3s: {list(resid_hw.index[anom].strftime('%Y-%m'))}")
    log(f"  resid 2025-04={fmt(resid_hw.loc['2025-04-01'], 2)}  3s={fmt(3*sigma_r, 2)}")

    # ---------- Q13 ----------
    log("\n========== QUESTAO 13 ==========")
    atk["soc"] = atk["soc"].astype(float)
    treino_m = atk[atk.ano.isin([2023, 2024])]
    teste_m = atk[atk.ano == 2025]
    vars13 = ["cvss", "tempo_deteccao_h", "soc", "treino", "fora_expediente"]
    ytr = treino_m.materializou.astype(float)
    yte = teste_m.materializou.astype(float)
    Xtr = sm.add_constant(treino_m[vars13].astype(float))
    Xte = sm.add_constant(teste_m[vars13].astype(float))
    logit13 = sm.Logit(ytr, Xtr).fit(disp=False)
    log(logit13.summary().as_text())
    log("odds ratios:")
    log(np.exp(logit13.params).round(4).to_string())
    verdade_log = {"cvss": 0.45, "tempo_deteccao_h": 0.06, "soc": -0.80, "treino": -0.08, "fora_expediente": 0.50}
    for k, v in verdade_log.items():
        est = logit13.params[k]
        lo, hi = logit13.conf_int().loc[k]
        log(f"  {k}: est={fmt(est, 4)} verdadeiro={v} IC contem={lo<=v<=hi}")

    dum_tr = pd.get_dummies(treino_m["tipo"], drop_first=True, prefix="tipo").astype(float)
    dum_te = pd.get_dummies(teste_m["tipo"], drop_first=True, prefix="tipo").astype(float)
    dum_te = dum_te.reindex(columns=dum_tr.columns, fill_value=0)
    Xtr2 = sm.add_constant(pd.concat([treino_m[vars13].astype(float), dum_tr], axis=1))
    logit13b = sm.Logit(ytr, Xtr2).fit(disp=False)
    log("Q13-b com dummies tipo:")
    log(logit13b.summary().as_text())

    tree = DecisionTreeClassifier(max_depth=3, random_state=15)
    tree.fit(treino_m[vars13], treino_m.materializou)
    log("Q13-c arvore:")
    log(export_text(tree, feature_names=vars13))

    def metricas(y, p, nome, thr=0.5):
        yhat = (p >= thr).astype(int)
        cm = confusion_matrix(y, yhat)
        log(f"{nome} thr={thr}")
        log(f"  CM TN FP FN TP: {cm.ravel().tolist()}")
        log(
            f"  acc={fmt(accuracy_score(y, yhat), 4)} prec={fmt(precision_score(y, yhat, zero_division=0), 4)} "
            f"rec={fmt(recall_score(y, yhat, zero_division=0), 4)} f1={fmt(f1_score(y, yhat, zero_division=0), 4)} "
            f"auc={fmt(roc_auc_score(y, p), 4)}"
        )
        return yhat, cm

    p_log = logit13.predict(Xte)
    p_tree = tree.predict_proba(teste_m[vars13])[:, 1]
    metricas(yte, p_log, "logistica")
    metricas(yte, p_tree, "arvore")

    med_perda = float(prd.perda_rs.median())
    log(f"Q13-e mediana perda (custo FN)={fmt(med_perda, 2)} custo FP=3000")

    def melhor_thr(y, p, c_fn, c_fp):
        best = None
        for thr in np.linspace(0.05, 0.95, 181):
            yhat = (p >= thr).astype(int)
            fp = int(((yhat == 1) & (y == 0)).sum())
            fn = int(((yhat == 0) & (y == 1)).sum())
            custo = fp * c_fp + fn * c_fn
            if best is None or custo < best[0]:
                best = (custo, thr, fp, fn)
        return best

    best_log = melhor_thr(yte.to_numpy(), np.asarray(p_log), med_perda, 3000)
    best_tree = melhor_thr(yte.to_numpy(), p_tree, med_perda, 3000)
    custo_05 = melhor_thr  # just compute 0.5
    def custo_thr(y, p, thr, c_fn, c_fp):
        yhat = (p >= thr).astype(int)
        fp = int(((yhat == 1) & (y == 0)).sum())
        fn = int(((yhat == 0) & (y == 1)).sum())
        return fp * c_fp + fn * c_fn, fp, fn
    c05, fp05, fn05 = custo_thr(yte.to_numpy(), np.asarray(p_log), 0.5, med_perda, 3000)
    log(f"  logistica melhor thr={fmt(best_log[1], 3)} custo={fmt(best_log[0], 2)} fp={best_log[2]} fn={best_log[3]}")
    log(f"  logistica thr=0,5 custo={fmt(c05, 2)} fp={fp05} fn={fn05}")
    log(f"  arvore melhor thr={fmt(best_tree[1], 3)} custo={fmt(best_tree[0], 2)}")

    # ---------- Q14 ----------
    log("\n========== QUESTAO 14 ==========")
    # frequencia 2026: previsao modelo 11 trimestres 13-16
    # lambda anual unidade = soma q=13..16 de pred
    un_pred = un.copy()
    lam_rows = []
    for q in range(13, 17):
        tmp = un.copy()
        tmp["trimestre"] = q
        tmp["lam"] = mod11.predict(tmp)
        lam_rows.append(tmp)
    lam_u = pd.concat(lam_rows).groupby("unidade", as_index=False)["lam"].sum()
    lam_u = lam_u.merge(un, on="unidade")
    log("lambda anual 2026 (Q11):")
    log(lam_u.round(3).to_string(index=False))
    log(f"lambda ANDI 2026 (ataques)={fmt(lam_u.lam.sum(), 3)}")

    # p medio por unidade: prever logistica com covariaveis medias dos ataques da unidade
    feat_u = atk.groupby("unidade")[vars13].mean().reset_index()
    feat_u = feat_u.merge(un[["unidade"]], on="unidade", how="right")
    # se unidade sem ataques, usar media global
    for c in vars13:
        feat_u[c] = feat_u[c].fillna(atk[c].mean())
    p_u = logit13.predict(sm.add_constant(feat_u[vars13].astype(float)))
    feat_u["p_mat"] = np.asarray(p_u)
    log("p_mat medio por unidade (logistica):")
    log(feat_u[["unidade", "p_mat"]].round(4).to_string(index=False))
    log(f"p medio ANDI={fmt(feat_u.p_mat.mean(), 4)}")

    # severidade por tipo: mu, sigma de ln(perda)
    sev = prd.groupby("tipo")["perda_rs"].apply(
        lambda s: pd.Series({"mu": np.log(s).mean(), "sigma": np.log(s).std(ddof=1), "n": len(s)})
    ).unstack()
    log("severidade lognormal por tipo:")
    log(sev.round(4).to_string())
    tipos = list(TIPOS_PROB.keys())
    p_tipos = np.array([TIPOS_PROB[t] for t in tipos])
    # usar probs empiricas (Parte B)
    p_tipos_emp = atk.tipo.value_counts(normalize=True).reindex(tipos).fillna(0).to_numpy()
    log(f"probs empiricas tipos={dict(zip(tipos, p_tipos_emp.round(4)))}")

    mu_t = np.array([sev.loc[t, "mu"] for t in tipos])
    sig_t = np.array([sev.loc[t, "sigma"] for t in tipos])

    # thinning
    lam_loss_u = lam_u.set_index("unidade").lam * feat_u.set_index("unidade").p_mat
    log(f"lambda perdas ANDI 2026={fmt(lam_loss_u.sum(), 3)}")

    def simular_perda_anual(rng, lam_vec, n_rep, mu, sig, ptipo, scale_mu=0.0, freq_mult=1.0):
        """lam_vec: taxas de perda por unidade; mistura de tipos."""
        lam_tot = float(lam_vec.sum() * freq_mult)
        n_evt = rng.poisson(lam_tot, size=n_rep)
        perdas = np.zeros(n_rep)
        # vetorizado por replica seria irregular; usar composição
        # Para n=1e5, soma de Poisson compostas:
        # aproximacao: para cada replica, se n=0 -> 0 senao soma lognormals
        # otimizacao: gerar todos os eventos de uma vez
        total_evt = n_evt.sum()
        if total_evt == 0:
            return perdas
        tipos_i = rng.choice(len(tipos), size=total_evt, p=ptipo)
        z = rng.normal(size=total_evt)
        vals = np.exp(mu[tipos_i] + scale_mu + sig[tipos_i] * z)
        # distribuir de volta
        idx = np.repeat(np.arange(n_rep), n_evt)
        perdas[:] = np.bincount(idx, weights=vals, minlength=n_rep)
        return perdas

    def metricas_perda(arr, nome):
        m = {
            "nome": nome,
            "media": arr.mean(),
            "mediana": np.median(arr),
            "dp": arr.std(ddof=1),
            "var95": np.quantile(arr, 0.95),
            "var99": np.quantile(arr, 0.99),
            "cvar95": arr[arr >= np.quantile(arr, 0.95)].mean(),
            "p30m": (arr > 30_000_000).mean(),
        }
        log(
            f"{nome}: media={fmt(m['media'], 2)} mediana={fmt(m['mediana'], 2)} dp={fmt(m['dp'], 2)} "
            f"VaR95={fmt(m['var95'], 2)} VaR99={fmt(m['var99'], 2)} CVaR95={fmt(m['cvar95'], 2)} "
            f"P>30mi={fmt(m['p30m'], 4)}"
        )
        return m

    rng = np.random.default_rng(202615)
    n_big = 100_000
    perda_base = simular_perda_anual(rng, lam_loss_u.to_numpy(), n_big, mu_t, sig_t, p_tipos_emp)
    m_base = metricas_perda(perda_base, "Q14-b baseline")

    log("Q14-c convergencia:")
    for n in (1000, 4000, 16000, 64000, 100000):
        sub = perda_base[:n]
        se = sub.std(ddof=1) / math.sqrt(n)
        log(f"  n={n}: media={fmt(sub.mean(), 2)} se={fmt(se, 2)} VaR95={fmt(np.quantile(sub, 0.95), 2)}")

    # controles: patch=95, treino=12, soc=1
    un_c = un.copy()
    un_c["patch"] = 95.0
    un_c["treino"] = 12.0
    un_c["soc"] = 1
    lam_c_rows = []
    for q in range(13, 17):
        tmp = un_c.copy()
        tmp["trimestre"] = q
        tmp["lam"] = mod11.predict(tmp)
        lam_c_rows.append(tmp)
    lam_c = pd.concat(lam_c_rows).groupby("unidade")["lam"].sum()

    # p com controles: atualizar soc, treino; reduzir tempo (efeito SOC)
    tempo_soc = atk.loc[atk.soc == 1, "tempo_deteccao_h"].mean()
    tempo_nosoc = atk.loc[atk.soc == 0, "tempo_deteccao_h"].mean()
    feat_c = feat_u.copy()
    feat_c["soc"] = 1.0
    feat_c["treino"] = 12.0
    # unidades que nao tinham SOC passam a ter tempo medio com SOC
    feat_c["tempo_deteccao_h"] = tempo_soc
    p_c = np.asarray(
        logit13.predict(sm.add_constant(feat_c[vars13].astype(float), has_constant="add"))
    )
    lam_loss_c = lam_c.to_numpy() * p_c
    log(f"Q14-d lambda ataques c/ controles={fmt(lam_c.sum(), 3)} lambda perdas={fmt(lam_loss_c.sum(), 3)}")
    log(f"  tempo medio sem SOC={fmt(tempo_nosoc, 3)} com SOC={fmt(tempo_soc, 3)}")
    dtempo = tempo_soc - feat_u.tempo_deteccao_h.mean()
    # shift mu da lognormal pelo beta1 estimado * delta tempo (unidades sem SOC)
    # mais simples: scale_mu = b1 * (tempo_soc - tempo_medio_historico das perdas)
    tempo_prd = prd.tempo_deteccao_h.mean()
    scale_mu = b1 * (tempo_soc - tempo_prd)
    log(f"  shift mu severidade={fmt(scale_mu, 5)} (beta1 * (tempo_SOC - tempo_medio perdas))")

    rng_c = np.random.default_rng(202615)  # CRN
    perda_ctrl = simular_perda_anual(rng_c, lam_loss_c, n_big, mu_t, sig_t, p_tipos_emp, scale_mu=scale_mu)
    m_ctrl = metricas_perda(perda_ctrl, "Q14-d controles")

    custo = 8_000_000
    economia = perda_base - perda_ctrl
    roi = (economia.mean() - custo) / custo
    p_pior = ((perda_ctrl + custo) > perda_base).mean()
    custo_max = economia.mean()
    log(f"Q14-e ROI={fmt(roi, 4)}  P(perda_ctrl+custo > baseline)={fmt(p_pior, 4)} custo_max medio={fmt(custo_max, 2)}")
    log(f"  reducao media={fmt(economia.mean(), 2)} reducao VaR95={fmt(m_base['var95']-m_ctrl['var95'], 2)}")

    # sensibilidade
    log("Q14-f sensibilidade (decisao: ROI>0):")
    rng_s = np.random.default_rng(202615)
    # baseline already have
    for label, sig_mult, freq_mult in [
        ("sigma -20%", 0.8, 1.0),
        ("sigma +20%", 1.2, 1.0),
        ("freq -10%", 1.0, 0.9),
        ("freq +10%", 1.0, 1.1),
    ]:
        rng1 = np.random.default_rng(202615)
        rng2 = np.random.default_rng(202615)
        pb = simular_perda_anual(rng1, lam_loss_u.to_numpy(), 20000, mu_t, sig_t * sig_mult, p_tipos_emp, freq_mult=freq_mult)
        pc = simular_perda_anual(rng2, lam_loss_c, 20000, mu_t, sig_t * sig_mult, p_tipos_emp, scale_mu=scale_mu, freq_mult=freq_mult)
        eco = (pb - pc).mean()
        roi_s = (eco - custo) / custo
        log(f"  {label}: perda_base={fmt(pb.mean(), 2)} perda_ctrl={fmt(pc.mean(), 2)} eco={fmt(eco, 2)} ROI={fmt(roi_s, 3)} vale={eco>custo}")

    # Q14-g gerador verdadeiro 2026
    from gerador_andi import inversa_exponencial, inversa_triangular, TIPOS_ATAQUE, N_UNIDADES

    def simular_verdadeiro_ano(rng, n_anos=10000):
        """12 meses de 2026, trimestres 13–16, sem campanha, perfil atual (vetorizado)."""
        n_u = len(un)
        soc_v = un.soc.to_numpy(dtype=float)
        treino_v = un.treino.to_numpy(dtype=float)
        lams = np.zeros((n_u, 12))
        for i, row in enumerate(un.itertuples()):
            for t in range(1, 13):
                q = 12 + math.ceil(t / 3)
                lams[i, t - 1] = (lambda_trim(row, q) / 3.0) * SAZONALIDADE[t]
        n_counts = rng.poisson(lams, size=(n_anos, n_u, 12))
        ano_idx, u_idx, _m_idx = np.nonzero(n_counts)
        counts = n_counts[ano_idx, u_idx, _m_idx]
        ano_rep = np.repeat(ano_idx, counts)
        u_rep = np.repeat(u_idx, counts)
        n_tot = len(ano_rep)
        probs = np.array([item["prob"] for item in TIPOS_ATAQUE], dtype=float)
        tipo_i = rng.choice(len(TIPOS_ATAQUE), size=n_tot, p=probs)
        fora = rng.binomial(1, 0.35, size=n_tot)
        theta = np.where(soc_v[u_rep] == 1, 4.0, 12.0)
        tempos = (-theta * np.log(1.0 - rng.uniform(0.0, 1.0, n_tot))) * np.where(fora == 1, 1.5, 1.0)
        a = np.array([item["cvss"][0] for item in TIPOS_ATAQUE])[tipo_i]
        c = np.array([item["cvss"][1] for item in TIPOS_ATAQUE])[tipo_i]
        b = np.array([item["cvss"][2] for item in TIPOS_ATAQUE])[tipo_i]
        u_cvss = rng.uniform(0.0, 1.0, n_tot)
        fc = (c - a) / (b - a)
        baixo = a + np.sqrt(np.maximum(0.0, u_cvss * (b - a) * (c - a)))
        alto = b - np.sqrt(np.maximum(0.0, (1.0 - u_cvss) * (b - a) * (b - c)))
        cvss = np.where(u_cvss < fc, baixo, alto)
        logit_p = (
            -2.8 + 0.45 * cvss + 0.06 * tempos
            - 0.80 * soc_v[u_rep] - 0.08 * treino_v[u_rep] + 0.50 * fora
        )
        pmat = 1.0 / (1.0 + np.exp(-logit_p))
        mat = rng.random(n_tot) < pmat
        medianas = np.array([item["mediana_rs"] for item in TIPOS_ATAQUE])[tipo_i]
        perda = np.exp(np.log(medianas) + 0.02 * tempos + rng.normal(0.0, 0.9, n_tot))
        perda = np.where(mat, perda, 0.0)
        return np.bincount(ano_rep, weights=perda, minlength=n_anos).astype(float)

    log("Q14-g simulando gerador verdadeiro (10.000 anos, vetorizado)...")
    rng_v = np.random.default_rng(202615)
    perda_true = simular_verdadeiro_ano(rng_v, 10_000)
    m_true = metricas_perda(perda_true, "Q14-g verdadeiro")
    log(
        f"  vies media (est-true)/true={fmt((m_base['media']-m_true['media'])/m_true['media'], 4)} "
        f"vies VaR95={fmt((m_base['var95']-m_true['var95'])/m_true['var95'], 4)}"
    )

    (SAIDA / "resultados.txt").write_text("\n".join(out_lines), encoding="utf-8")
    np.save(SAIDA / "perda_base.npy", perda_base)
    np.save(SAIDA / "perda_ctrl.npy", perda_ctrl)
    np.save(SAIDA / "perda_true.npy", perda_true)
    log(f"\nSalvo em {SAIDA}")


if __name__ == "__main__":
    main()
