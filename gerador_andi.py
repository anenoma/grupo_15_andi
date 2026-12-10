"""
Estudo de Caso: Risco Cibernético por Simulação de Monte Carlo (ANDI)
Parte A — Modelo Gerador de Dados e Questão 1 (Implementação e Transformação Inversa)
Disciplina: Análise Estatística de Dados e Informações (AEDI) — PPCA/UnB
"""

import argparse
import calendar
import math
from pathlib import Path
import numpy as np
import pandas as pd


# ==============================================================================
# PASSO 1 (Seção 12.2): MODELAR
# Definição dos parâmetros estruturais, sazonais, categóricos e equações do sistema
# ==============================================================================

N_UNIDADES = 24
N_MESES = 36  # t = 1 (jan/2023) até t = 36 (dez/2025)
ANO_INICIAL = 2023

# Índices sazonais mensais S_m (média = 1.0)
SAZONALIDADE = {
    1: 0.90, 2: 0.85, 3: 1.10, 4: 1.10,
    5: 1.00, 6: 0.95, 7: 0.90, 8: 0.95,
    9: 1.00, 10: 1.05, 11: 1.15, 12: 1.05,
}

# Tabela de tipos de ataque, probabilidades, parâmetros CVSS Triangular (min, moda, max)
# e mediana da perda (R$)
TIPOS_ATAQUE = [
    {"tipo": "Phishing",                    "prob": 0.35, "cvss": (2.0, 5.0, 8.0),  "mediana_rs": 15_000.0},
    {"tipo": "Força bruta",                 "prob": 0.20, "cvss": (2.0, 4.0, 7.0),  "mediana_rs": 10_000.0},
    {"tipo": "Malware",                     "prob": 0.15, "cvss": (4.0, 6.0, 9.0),  "mediana_rs": 30_000.0},
    {"tipo": "Exploração de vulnerabilidade", "prob": 0.15, "cvss": (5.0, 7.5, 10.0), "mediana_rs": 45_000.0},
    {"tipo": "DDoS",                        "prob": 0.10, "cvss": (3.0, 5.0, 8.0),  "mediana_rs": 25_000.0},
    {"tipo": "Ransomware",                  "prob": 0.05, "cvss": (6.0, 8.5, 10.0), "mediana_rs": 150_000.0},
]


# ==============================================================================
# QUESTÃO 1-b (Seção 12.5): TRANSFORMAÇÃO INVERSA F^{-1}(U)
# ==============================================================================

def inversa_exponencial(u: np.ndarray, media_theta: float) -> np.ndarray:
    """
    F(x) = 1 - exp(-x / theta) = u  =>  F^{-1}(u) = -theta * ln(1 - u)
    """
    return -media_theta * np.log(1.0 - u)


def inversa_triangular(u: np.ndarray, a: float, c: float, b: float) -> np.ndarray:
    """
    Transformação inversa da Triangular(min=a, moda=c, max=b):
      Se u < (c - a) / (b - a): x = a + sqrt(u * (b - a) * (c - a))
      Caso contrário:           x = b - sqrt((1 - u) * (b - a) * (b - c))
    """
    fc = (c - a) / (b - a)
    baixo = a + np.sqrt(np.maximum(0.0, u * (b - a) * (c - a)))
    alto = b - np.sqrt(np.maximum(0.0, (1.0 - u) * (b - a) * (b - c)))
    return np.where(u < fc, baixo, alto)


def verificar_transformacoes_inversas(rng: np.random.Generator, n_amostras: int = 100_000) -> None:
    """Compara as implementações manuais F^{-1}(U) com as funções prontas do NumPy."""
    u = rng.uniform(0.0, 1.0, size=n_amostras)

    # Teste Exponencial (theta = 4.0)
    exp_manual = inversa_exponencial(u, media_theta=4.0)
    exp_lib = rng.exponential(scale=4.0, size=n_amostras)

    # Teste Triangular (a=2, c=5, b=8)
    tri_manual = inversa_triangular(u, a=2.0, c=5.0, b=8.0)
    tri_lib = rng.triangular(left=2.0, mode=5.0, right=8.0, size=n_amostras)

    print("\n--- Verificação Questão 1-b: Transformação Inversa vs. Biblioteca ---")
    print(f"Exponencial (theta=4) | Manual: média={exp_manual.mean():.4f}, dp={exp_manual.std():.4f} "
          f"| NumPy: média={exp_lib.mean():.4f}, dp={exp_lib.std():.4f}")
    print(f"Triangular (2, 5, 8)  | Manual: média={tri_manual.mean():.4f}, dp={tri_manual.std():.4f} "
          f"| NumPy: média={tri_lib.mean():.4f}, dp={tri_lib.std():.4f}")


# ==============================================================================
# PASSOS 2 e 3 (Seção 12.2): SORTEAR E CALCULAR (Etapas A1 a A5)
# ==============================================================================

def gerar_bases_andi(num_grupo: int, pasta_saida: Path) -> None:
    semente = 202600 + num_grupo
    rng = np.random.default_rng(semente)
    print(f"Executando gerador ANDI | Grupo: {num_grupo} | Semente: {semente}")

    # Validação da Questão 1-b com gerador auxiliar para não alterar a sequência principal
    verificar_transformacoes_inversas(np.random.default_rng(semente))

    # --------------------------------------------------------------------------
    # ETAPA A1: Perfil das 24 unidades (fixo nos 36 meses)
    # --------------------------------------------------------------------------
    unidades_ids = [f"U{u:02d}" for u in range(1, N_UNIDADES + 1)]
    servicos = rng.integers(10, 31, size=N_UNIDADES)  # Uniforme discreta {10, ..., 30}
    u_patch = rng.uniform(0.0, 1.0, size=N_UNIDADES)
    patch = inversa_triangular(u_patch, a=60.0, c=80.0, b=95.0)  # Triangular(60, 80, 95)
    treino = rng.uniform(0.0, 12.0, size=N_UNIDADES)  # Uniforme contínua (0, 12)
    soc = rng.binomial(1, 0.40, size=N_UNIDADES)  # Bernoulli(p=0.40)

    df_unidades = pd.DataFrame({
        "unidade": unidades_ids,
        "servicos": servicos,
        "patch": np.round(patch, 2),
        "treino": np.round(treino, 2),
        "soc": soc,
    })

    # Estruturas auxiliares para o laço temporal
    nomes_tipos = [item["tipo"] for item in TIPOS_ATAQUE]
    probs_tipos = [item["prob"] for item in TIPOS_ATAQUE]
    mapa_tipos = {item["tipo"]: item for item in TIPOS_ATAQUE}

    registros_ataques = []
    registros_perdas = []
    seq_ataque = 1
    seq_perda = 1

    # --------------------------------------------------------------------------
    # ETAPAS A2, A3, A4 e A5: Laço nos 36 meses e 24 unidades
    # --------------------------------------------------------------------------
    for t in range(1, N_MESES + 1):
        ano = ANO_INICIAL + (t - 1) // 12
        mes = ((t - 1) % 12) + 1
        trimestre = math.ceil(t / 3)
        dias_no_mes = calendar.monthrange(ano, mes)[1]
        c_t = 1.8 if t == 28 else 1.0  # Campanha coordenada em abril/2025 (t=28)
        s_m = SAZONALIDADE[mes]

        for idx_u, row_u in df_unidades.iterrows():
            u_id = row_u["unidade"]
            u_servicos = row_u["servicos"]
            u_patch = row_u["patch"]
            u_treino = row_u["treino"]
            u_soc = row_u["soc"]

            # Etapa A2: Frequência de ataques (Poisson)
            lambda_trim = (
                8.0
                + 0.50 * u_servicos
                - 0.08 * u_patch
                - 0.20 * u_treino
                - 1.40 * u_soc
                + 0.15 * trimestre
            )
            lambda_ut = (lambda_trim / 3.0) * s_m * c_t
            n_ataques = int(rng.poisson(lam=lambda_ut))

            if n_ataques == 0:
                continue

            # Etapa A3: Atributos de cada ataque
            dias = rng.integers(1, dias_no_mes + 1, size=n_ataques)
            tipos_sorteados = rng.choice(nomes_tipos, size=n_ataques, p=probs_tipos)
            fora_exp = rng.binomial(1, 0.35, size=n_ataques)

            theta_base = 4.0 if u_soc == 1 else 12.0
            u_tempo = rng.uniform(0.0, 1.0, size=n_ataques)
            tempos_base = inversa_exponencial(u_tempo, media_theta=theta_base)
            tempos_deteccao = tempos_base * np.where(fora_exp == 1, 1.5, 1.0)

            for k in range(n_ataques):
                tipo_k = tipos_sorteados[k]
                info_tipo = mapa_tipos[tipo_k]
                a_cvss, c_cvss, b_cvss = info_tipo["cvss"]

                u_cvss = rng.uniform(0.0, 1.0)
                cvss_k = round(float(inversa_triangular(np.array([u_cvss]), a_cvss, c_cvss, b_cvss)[0]), 1)
                tempo_k = round(float(tempos_deteccao[k]), 2)
                fora_k = int(fora_exp[k])
                data_str = f"{ano:04d}-{mes:02d}-{int(dias[k]):02d}"

                # Etapa A4: Materialização em perda (Modelo Logístico)
                logit_p = (
                    -2.8
                    + 0.45 * cvss_k
                    + 0.06 * tempo_k
                    - 0.80 * u_soc
                    - 0.08 * u_treino
                    + 0.50 * fora_k
                )
                p_mat = 1.0 / (1.0 + math.exp(-logit_p))
                materializou = int(rng.binomial(1, p_mat))

                id_ataque_str = f"ATK{seq_ataque:06d}"
                seq_ataque += 1

                registros_ataques.append({
                    "id_ataque": id_ataque_str,
                    "unidade": u_id,
                    "data": data_str,
                    "ano": ano,
                    "mes": mes,
                    "trimestre": trimestre,
                    "tipo": tipo_k,
                    "fora_expediente": fora_k,
                    "cvss": cvss_k,
                    "tempo_deteccao_h": tempo_k,
                    "materializou": materializou,
                })

                # Etapa A5: Severidade Lognormal (somente se materializou == 1)
                if materializou == 1:
                    eps_i = float(rng.normal(loc=0.0, scale=0.9))
                    ln_perda = math.log(info_tipo["mediana_rs"]) + 0.02 * tempo_k + eps_i
                    perda_rs = round(math.exp(ln_perda), 2)

                    registros_perdas.append({
                        "id_perda": f"PRD{seq_perda:06d}",
                        "id_ataque": id_ataque_str,
                        "unidade": u_id,
                        "data": data_str,
                        "tipo": tipo_k,
                        "tempo_deteccao_h": tempo_k,
                        "perda_rs": perda_rs,
                    })
                    seq_perda += 1

    df_ataques = pd.DataFrame(registros_ataques)
    df_perdas = pd.DataFrame(registros_perdas)

    # --------------------------------------------------------------------------
    # BASES DERIVADAS (Produzidas programaticamente)
    # --------------------------------------------------------------------------

    # 1) painel_trimestral.csv (24 unidades x 12 trimestres = 288 linhas)
    grade_painel = pd.MultiIndex.from_product(
        [df_unidades["unidade"], range(1, 13)],
        names=["unidade", "trimestre"]
    ).to_frame(index=False)

    agg_ataques_trim = (
        df_ataques.groupby(["unidade", "trimestre"], as_index=False)
        .agg(n_ataques=("id_ataque", "count"), n_perdas=("materializou", "sum"))
    )
    df_perdas_trim = df_perdas.merge(df_ataques[["id_ataque", "trimestre"]], on="id_ataque", how="left")
    agg_perdas_trim = (
        df_perdas_trim.groupby(["unidade", "trimestre"], as_index=False)
        .agg(perda_total=("perda_rs", "sum"))
    )

    df_painel = (
        grade_painel
        .merge(agg_ataques_trim, on=["unidade", "trimestre"], how="left")
        .merge(agg_perdas_trim, on=["unidade", "trimestre"], how="left")
        .merge(df_unidades, on="unidade", how="left")
    )
    df_painel["n_ataques"] = df_painel["n_ataques"].fillna(0).astype(int)
    df_painel["n_perdas"] = df_painel["n_perdas"].fillna(0).astype(int)
    df_painel["perda_total"] = df_painel["perda_total"].fillna(0.0).round(2)

    # 2) serie_mensal.csv (36 meses)
    meses_ref = [f"{ANO_INICIAL + (t - 1) // 12:04d}-{((t - 1) % 12) + 1:02d}" for t in range(1, N_MESES + 1)]
    grade_mensal = pd.DataFrame({"mes_ref": meses_ref})

    df_ataques["mes_ref"] = df_ataques["data"].str.slice(0, 7)
    df_perdas["mes_ref"] = df_perdas["data"].str.slice(0, 7)

    agg_ataques_mes = (
        df_ataques.groupby("mes_ref", as_index=False)
        .agg(n_ataques=("id_ataque", "count"), n_perdas=("materializou", "sum"))
    )
    agg_perdas_mes = (
        df_perdas.groupby("mes_ref", as_index=False)
        .agg(perda_total=("perda_rs", "sum"))
    )

    df_serie_mensal = (
        grade_mensal
        .merge(agg_ataques_mes, on="mes_ref", how="left")
        .merge(agg_perdas_mes, on="mes_ref", how="left")
    )
    df_serie_mensal["n_ataques"] = df_serie_mensal["n_ataques"].fillna(0).astype(int)
    df_serie_mensal["n_perdas"] = df_serie_mensal["n_perdas"].fillna(0).astype(int)
    df_serie_mensal["perda_total"] = df_serie_mensal["perda_total"].fillna(0.0).round(2)

    # Remove coluna auxiliar mes_ref de ataques.csv para manter o esquema limpo
    df_ataques = df_ataques.drop(columns=["mes_ref"])

    # --------------------------------------------------------------------------
    # PASSO 4 (Seção 12.2): ANALISAR / EXPORTAR E VALIDAR
    # --------------------------------------------------------------------------
    pasta_saida.mkdir(parents=True, exist_ok=True)
    df_unidades.to_csv(pasta_saida / "unidades.csv", index=False)
    df_ataques.to_csv(pasta_saida / "ataques.csv", index=False)
    df_perdas.to_csv(pasta_saida / "perdas.csv", index=False)
    df_painel.to_csv(pasta_saida / "painel_trimestral.csv", index=False)
    df_serie_mensal.to_csv(pasta_saida / "serie_mensal.csv", index=False)

    print("\n--- Resumo das Bases Geradas ---")
    print(f"unidades.csv          : {len(df_unidades)} linhas")
    print(f"ataques.csv           : {len(df_ataques)} linhas")
    print(f"perdas.csv            : {len(df_perdas)} linhas (taxa materialização: {len(df_perdas)/len(df_ataques):.2%})")
    print(f"painel_trimestral.csv : {len(df_painel)} linhas")
    print(f"serie_mensal.csv      : {len(df_serie_mensal)} linhas")
    print(f"Perda total 36 meses  : R$ {df_perdas['perda_rs'].sum():,.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador de Dados ANDI — Parte A (SMC)")
    parser.add_argument("--grupo", type=int, required=True, help="Número do grupo (ex: 7 -> semente 202607)")
    parser.add_argument("--saida", type=str, default="dados", help="Diretório de saída dos CSVs")
    args = parser.parse_args()

    gerar_bases_andi(num_grupo=args.grupo, pasta_saida=Path(args.saida))