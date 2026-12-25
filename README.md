# IronTrack Analytics — Inteligência Operacional em Logística Ferroviária & Cargas Pesadas

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.1%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Standards](https://img.shields.io/badge/ANTT-AAR%20Class%20I%20%7C%20PTC-6366F1?style=for-the-badge)](#2-kpis-principais-analisados--regras-de-negócio)
[![PEP 8](https://img.shields.io/badge/PEP%208-Compliant-10B981?style=for-the-badge)](#auditoria-e-certificação-técnica)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_rail_freight_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/irontrack-rail-freight-projeto/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/wendellbarbosacosta-cmyk/irontrack-rail-freight-projeto/actions/workflows/ci.yml)

> **Segmento:** Logística Ferroviária, Transporte de Cargas Pesadas & Escoamento Intermodal (**ANTT · AAR Class I Railroads · Wayside IoT + PTC · Trip Optimizer · Pátios IA**)

---

## 1. Contexto do Problema de Negócio

Grandes concessionárias ferroviárias de carga pesada (*heavy-haul* Class I) operam sob margens altamente sensíveis à velocidade média comercial, ao giro de vagões em pátios intermodais e à eficiência energética das locomotivas diesel-elétricas. Quando composições unitárias de 120 vagões operam sob despacho manual via rádio-voz e sem monitoramento preditivo de via (*Wayside IoT* — detectores de caixa quente *Hotbox* e impacto de roda *WILD*), o resultado é um efeito cascata de retenções em pátio (*Terminal Dwell Time*), queima excessiva de diesel em marchas lentas e multas de *demurrage* ferroviário-portuário.

Neste estudo, auditamos **500 composições ferroviárias** distribuídas em **5 corredores estratégicos** (movimentando **501,97 Bilhões de TKU/ano**) para diagnosticar **R$ 1.123,78 milhões/ano** em perdas operacionais — dos quais **R$ 888,11 milhões/ano (79,0%) são diretamente evitáveis** — e estruturar um plano de digitalização de alto retorno (**Plano Ferrovia 4.0**).

---

## 2. KPIs Principais Analisados & Regras de Negócio

O pipeline em Python (`pipeline_rail_freight_analytics.py`, aderente à **PEP 8**) aplica três regras de governança alinhadas aos padrões **ANTT** e **AAR Class I**:

| KPI Executivo | Baseline Auditado | Meta ANTT / AAR | Regra de Classificação de Risco |
| :--- | :---: | :---: | :--- |
| **Velocidade Média Comercial (VMC)** | **22,5 km/h** | **>= 26,0 km/h** | Elite `>= 26,0` · Moderado `20,0–25,9` · Crítico `< 20,0 km/h` (**262 trens**) |
| **Terminal Dwell Time (Permanência em Pátio)** | **26,9 h** | **<= 18,0 h** | Ágil `<= 18,0h` · Moderado `18,1–28,0h` · Crítico `> 28,0h` (**270 trens**) |
| **Consumo Específico de Diesel (Tração)** | **5,07 L/kTKB** | **<= 4,20 L/kTKB** | Eficiente `<= 4,20` · Moderado `4,21–5,20` · Severo `> 5,20` (**270 trens**) |
| **Confiabilidade de Ativos (Locomotivas/Via)** | **91,7%** | **>= 96,0%** | Monitoramento de alertas Wayside Hotbox/WILD e interrupções |
| **Exposição Financeira Evitável** | **R$ 888,11M/ano** | Redução >= 80% | Soma de Estadia/Demurrage (**R$ 481,69M**), Excesso Diesel (**R$ 376,93M**) e Interrupções (**R$ 265,16M**) |

---

## 3. Principais Insights Visuais Obtidos (Storytelling Q1–Q3)

### Q1 · Onde o gargalo ferroviário realmente drena o EBITDA da malha?
- **Concentração de Pareto por Corredor:** Apenas 2 corredores — **Norte-Sul Grãos (MT → Santos)** com **39,3%** (**R$ 348,60M**) e **Sudeste Minério & Siderurgia (MG → RJ/SP)** com **31,5%** (**R$ 279,53M**) — concentram **70,7% (R$ 628,13M)** de toda a perda evitável da malha.
- **Concentração por Tipo de Composição:** **Trens Unitários de Grãos (120 Vagões Hopper)** (**42,3%**, R$ 375,31M) e **Composições Pesadas de Minério & Aço (GDT)** (**30,4%**, R$ 270,39M) respondem por **72,7% (R$ 645,69M)** do vazamento financeiro.
- **Benchmark Interno:** O **Corredor Sul Intermodal & Contêineres (PR/SC → Paranaguá)**, com **82,6%** de cobertura Wayside/PTC, atinge VMC de **27,8 km/h**, Dwell de **18,0 h** e responde por apenas **1,7% (R$ 14,76M)** das perdas.

![Pareto de Perdas Evitáveis por Corredor Ferroviário](outputs_irontrack/01_pareto_corredores_irontrack.png)

### Q2 · Qual o impacto causal do monitoramento Wayside IoT + PTC Digital vs. Despacho Legado?
- A matriz de dispersão interativa (`VMC × Terminal Dwell Time`) evidencia dois regimes operacionais completamente distintos:
  - **Wayside IoT + PTC Digital (230 composições — 46,0%):** VMC de **29,3 km/h**, Dwell de **16,0 h**, diesel de **3,98 L/kTKB** e perda média de **R$ 391,8k/trem**.
  - **Despacho Legado / Rádio-Voz (270 composições — 54,0%):** VMC cai para **16,7 km/h** (-12,6 km/h), Dwell dispara para **36,1 h** (+20,1 h), diesel sobe para **5,99 L/kTKB** (+2,01 L/kTKB) e a perda média salta para **R$ 3,83M/trem** — **`9,8x` mais caro por composição**.
- Composições em **Congestionamento Crítico (< 20 km/h)** custam **`10,0x` mais** por composição do que trens em **Escoamento Elite (>= 26 km/h)**.

Explorar matriz interativa (Plotly Dark + CDN): [02_matriz_vmc_dwell_interativa.html](outputs_irontrack/02_matriz_vmc_dwell_interativa.html)

### Q3 · O Plano Ferrovia 4.0 recupera as metas duplas ANTT/AAR com payback executivo?
Simulando o rollout combinado de 3 alavancas tecnológicas com **CAPEX total de R$ 140,00 milhões**:
1. **Sensores Wayside IoT (Hotbox/WILD) + PTC Digital (R$ 68,00M):** Elimina bloqueios de via e licenciamento manual.
2. **Trip Optimizer Embarcado (R$ 38,00M):** Condução semiautônoma otimizando entalhes de aceleração diesel no perfil altimétrico.
3. **Orquestração Preditiva de Pátios & Cruzamentos via IA (R$ 34,00M):** Sincroniza janelas portuárias e pátios de cruzamento.

- **Resultados Projetados (331 composições impactadas):**
  - **VMC:** `22,5 km/h` → **`28,3 km/h`** (`+5,8 km/h` · **Meta ANTT OK >= 26,0 km/h**)
  - **Terminal Dwell Time:** `26,9 h` → **`17,4 h`** (`-9,4 h` · **Meta AAR OK <= 18,0 h**)
  - **Consumo de Diesel:** `5,07 L/kTKB` → **`4,12 L/kTKB`** (abaixo da meta `<= 4,20 L/kTKB`)
  - **Congestionamento Crítico (< 20 km/h):** `262 trens` → **`0 trens (-100%)`**
  - **Economia Anual:** **R$ 867,95 milhões/ano** · **Ganho Líquido Ano 1:** **R$ 727,95 milhões** · **ROI:** **6,20x** · **Payback:** **1,9 meses**.

---

## 4. Como Executar Localmente

```bash
git clone https://github.com/wendellbarbosacosta-cmyk/irontrack-rail-freight-projeto.git
cd irontrack-rail-freight-projeto

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -v
python pipeline_rail_freight_analytics.py
```

**Artefatos gerados em `outputs_irontrack/`:**
- `01_pareto_corredores_irontrack.png` (Seaborn 300 DPI — Q1)
- `02_matriz_vmc_dwell_interativa.html` (Plotly Dark interativo via CDN — Q2)

**Base calibrada preservada na raiz:**
- `dataset_ferrovia_cargas_irontrack.csv` (500 composições, 19 colunas, 0 nulos — nunca sobrescrita pelo pipeline)

---

## 5. Próximos Passos (Fase 2 — Evolução do Produto Analítico)

1. **Telemetria Wayside em Tempo Real (Kafka + Spark Streaming):** Ingerir leituras de sensores *Hotbox*, *Acoustic Bearing* e *WILD* a cada passagem de eixo para disparar alertas preditivos antes de fraturas de rolamento ou descarrilamentos.
2. **Otimização Combinatória de Grade Ferroviária (OR-Tools / MILP):** Substituir heurísticas de cruzamento em linha singela por programação inteira mista conectada às filas de navios nos portos de Santos, Paranaguá e Itaqui.
3. **Gêmeo Digital de Tração & Descarbonização (Escopo 1):** Modelar substituição gradual de locomotivas diesel antigas por tração híbrida bateria-diesel e biodiesel B20+, integrando créditos de carbono ao P&L por corredor.
4. **Manutenção Preditiva de Via Permanente (Visão Computacional):** Usar câmeras embarcadas em carros-controle para detectar dormentes degradados, fissuras de trilho e lastro contaminado com modelos de segmentação.

---

## Auditoria e Certificação Técnica

Auditoria técnica concluída em **25/12/2026** com as seguintes validações e melhorias aplicadas:
- **Parser booleano seguro (`parse_bool_flag`):** no CSV calibrado (`dataset_ferrovia_cargas_irontrack.csv`), `has_wayside_ptc` é codificada como `"Sim"`/`"Nao"` — o script original quebrava com `KeyError` e coagia `"Nao"` para `True`. Corrigido com `pd.api.types.is_numeric_dtype` (`StringDtype`-safe no Pandas 3 / Python 3.14) e mapeamento explícito.
- **Alinhamento de schema canônico:** corrigida a inconsistência `fuel_tier` → `fuel_efficiency_tier`, sincronizando todas as 19 colunas (500 composições, 0 nulos, identidade financeira exata com erro máximo `0.0`).
- **Preservação da base calibrada:** adicionada `load_or_generate_dataset()`, mantendo o CSV auditado intacto sem sobrescrita.
- **Vetorização completa (NumPy/Pandas):** removidos o loop gerador (`generate_synthetic_rail_dataset`), `.apply()` em `apply_business_rules()` e `itertuples()` de `simulate_ferrovia_4_0()`.
- **Qualidade visual e CLI:** backend headless `matplotlib.use("Agg")`, proteção UTF-8 no `stdout`, Seaborn atualizado com `hue`/`legend=False` (eliminando warnings), gráfico Pareto em 300 DPI com rótulos de valor e percentual, e matriz Plotly Dark leve via `include_plotlyjs="cdn"`.
- **Qualidade automatizada:** suíte com **10 testes unitários Pytest (10/10 aprovados)** cobrindo integridade de schema, identidades financeiras, parser booleano, classificadores de tier, Q1/Q2/Q3, determinismo e exportação visual, integrada ao **GitHub Actions CI**.

---

## Autor

**Wendell Barbosa Costa**  
Data Analyst  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)
