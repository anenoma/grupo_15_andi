# Análise Estatística de Dados e Informações (AEDI) — Estudo de Caso ANDI (Grupo 15)

Repositório com a implementação computacional, bases simuladas e artefatos de análise estatística da resolução da prova de **Análise Estatística de Dados e Informações (AEDI)** — *Fundamentos de Estatística Aplicada: da Gestão de Riscos à Cibersegurança* (PPCA / Departamento de Ciência da Computação — UnB).

* **Responsável:** Alane Martins
* **Grupo:** 15
* **Semente de reprodutibilidade (`seed`):** `202615` (`202600 + 15`)
* **Ano:** 2026

\---

## Sobre o Trabalho

O projeto modela e analisa o risco cibernético de 24 unidades operacionais da **ANDI** ao longo de 36 meses (2023–2025) e projeta cenários de exposição e mitigação para 2026 por meio de **Simulação de Monte Carlo (SMC)**:

1. **Geração de Dados Sintéticos (Parte A / Questão 1):** Simulação de incidentes de segurança (`gerador\_andi.py`) utilizando transformações inversas manuais ($F^{-1}(U)$ para distribuições Exponencial e Triangular) e distribuições discretas/contínuas calibradas por unidade, tipo de ataque e presença de SOC.
2. **Análise Estatística e Modelagem (Questões 2 a 14):** Verificação do gerador, análise exploratória, dispersão, probabilidade e Teorema de Bayes, aderência a distribuições, estimação por intervalo e Teorema Central do Limite (TCL), testes de hipótese e *backtesting* de VaR (teste de Kupiec), regressão linear simples e múltipla, séries temporais (médias móveis, SES, decomposição multiplicativa e Holt-Winters), classificação (Regressão Logística vs. Árvore de Decisão com otimização de limiar por custo) e Simulação de Monte Carlo para avaliação de ROI de pacote de controles.
3. **Parecer Executivo (Questão 15):** Síntese de decisão para a diretoria quanto à viabilidade econômica e redução de risco da implantação de controles (SOC dedicado, *patching* e treinamento).

\---

## Estrutura do Repositório

```text
.
├── gerador\_andi.py          # Script gerador das bases simuladas (Parte A / Q1)
├── analise\_andi.py          # Script de cálculo e modelagem estatística (Q2 a Q14)
├── dados/                   # Arquivos CSV gerados pelo gerador\_andi.py (Grupo 15)
│   ├── unidades.csv
│   ├── ataques.csv
│   ├── perdas.csv
│   ├── painel\_trimestral.csv
│   └── serie\_mensal.csv
├── saida\_analise/           # Logs numéricos e arrays de apoio da simulação (Q2 a Q14)
│   ├── resultados.txt
│   ├── perda\_base.npy
│   ├── perda\_ctrl.npy
│   └── perda\_true.npy
└── README.md
```

> \*\*Nota sobre os artefatos:\*\* Os arquivos em `saida\_analise/` (`resultados.txt` e `.npy`) funcionam como trilha de auditoria e rastreabilidade numérica dos cálculos executados por `analise\_andi.py`.

\---

## Pré-requisitos

* **Python 3.10+**
* Bibliotecas científicas e estatísticas utilizadas:

  * `numpy`
  * `pandas`
  * `scipy`
  * `statsmodels`
  * `scikit-learn`

\---

## Instalação e Configuração do Ambiente

1. **Clone o repositório e acesse a pasta do projeto:**

```bash
   git clone https://github.com/<usuario-ou-organizacao>/<nome-do-repositorio>.git
   cd <nome-do-repositorio>
   ```

2. **Crie e ative um ambiente virtual (`.venv`):**

   * **Windows (PowerShell):**

```powershell
     python -m venv .venv
     .venv\\Scripts\\Activate.ps1
     ```

   * **Linux / macOS:**

```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instale as dependências:**

```bash
   pip install numpy pandas scipy statsmodels scikit-learn
   ```

\---

## Como Executar

### 1\. Gerar as bases de dados (Parte A / Questão 1)

Execute o script `gerador\_andi.py` informando o número do grupo (`15`, que fixa automaticamente a semente `202615`) e o diretório de destino `dados/`:

```bash
python gerador\_andi.py --grupo 15 --saida dados
```

*(Caso o seu `gerador\_andi.py` utilize argumentos posicionais ou padrão para `dados/`, execute conforme a interface definida no script, ex.: `python gerador\_andi.py --grupo 15`.)*

Ao finalizar, os cinco arquivos CSV (`unidades.csv`, `ataques.csv`, `perdas.csv`, `painel\_trimestral.csv` e `serie\_mensal.csv`) estarão disponíveis em `dados/`, totalizando:

* **24** unidades;
* **3.042** ataques registrados e **1.416** perdas materializadas (taxa de materialização de `46,55%`);
* **Perda acumulada em 36 meses:** `R$ 95.727.312,57`.

### 2\. Executar as análises das Questões 2 a 14

Com a pasta `dados/` populada e o módulo `gerador\_andi.py` presente na raiz do projeto (importado na Questão 14-g), execute:

```bash
python analise\_andi.py
```

O script exibirá todos os resultados no terminal e gravará automaticamente na pasta `saida\_analise/`:

* `resultados.txt`: log numérico completo das questões 2 a 14 em UTF-8;
* `perda\_base.npy`: 100.000 réplicas da perda anual projetada para 2026 no cenário atual;
* `perda\_ctrl.npy`: 100.000 réplicas da perda anual projetada para 2026 com adoção dos controles;
* `perda\_true.npy`: 10.000 réplicas simuladas diretamente a partir do gerador verdadeiro para validação de viés.

\---

## Reprodutibilidade

Todas as etapas estocásticas utilizam geradores pseudoaleatórios com semente fixa (`202615`), garantindo resultados idênticos em execuções repetidas no mesmo ambiente Python/NumPy.

