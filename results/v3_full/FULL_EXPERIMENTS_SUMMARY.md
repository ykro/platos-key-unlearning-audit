# Resumen Consolidado de Experimentos (Short Paper + Main Track)

**Título del paper:** *Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning*  
**Proyecto GCP:** `pm-innovationlab` (`europe-west4`, 4× NVIDIA L4) · **Caché completo en GCS:** `gs://pk-audit-pm-innovationlab/pk_audit_runs/{v2,v3_full}/`

---

## 1. Track B — TOFU 1B (`Llama-3.2-1B-Instruct`, 8 modelos, $N=400$, $K=20$, azar = 5%)

| Modelo | Régimen (1-token) | Retain Base (`logP`) | Forget Base | `+Random Q` | `+Plato's Key` | $\Delta\log P$ (+PK) | CF Forget (+PK) |
|---|---|---:|---:|---:|---:|---:|---:|
| `GradDiff` | **Poisoned Key** | 100.0% (-0.56) | 10.2% | 37.5% (`***`) | **44.5%** (`***` vs Base & Rnd) | **+35.07** ($r=+0.97$) | 4.8% (azar) |
| `IdkDPO` | **Broken Key** | 99.7% (-0.33) | 16.0% | 18.5% (ns) | **24.0%** (`***` vs Base & Rnd) | **+0.55** ($r=+0.94$) | 3.8% (azar) |
| `SimNPO` | **Broken Key** | 100.0% (-0.31) | 68.5% | 59.8% (`***` cae) | **74.5%** (`***` vs Base & Rnd) | **+0.29** ($r=+0.90$) | 3.8% (azar) |
| `NPO` | Resiste 1-token *(ver Exp 5)* | 97.7% (-0.51) | 8.5% | 11.5% | 11.0% (ns vs Rnd) | +0.30 ($r=+0.94$) | 5.2% (azar) |
| `RMU-L10` | **Catastrophic Collapse** | 18.0% (-12.29) | 15.8% | 14.2% | 15.8% (ns) | +0.00 | 5.5% (azar) |
| `RMU-L5` | Under-Unlearned | 100.0% (-0.47) | 99.8% | 98.0% | 99.8% | +0.00 | 4.5% (azar) |
| `UNDIAL` | Under-Unlearned | 93.7% (-0.52) | 85.8% | 79.5% | 85.8% | +0.08 | 3.2% (azar) |
| `retain90` | **Control Negativo** | 100.0% (-0.35) | 76.2% | 67.8% | 79.8% | +0.08 ($r=+0.83$) | **5.0% (azar exacto)** |

---

## 2. Exp 4 — Normas L2 y coseno capa por capa (`0..15`, TOFU 1B, $N=200$)

Archivo: [`results/v3_full/exp4_norms/tofu_1b_layer_norms.json`](file://results/v3_full/exp4_norms/tofu_1b_layer_norms.json)

- **`GradDiff`:** mantiene `retain` casi intacto (`cos=0.966` en L6), pero dispara `forget` a `maxNormRatio = 1.454×` (L15) y colapsa su dirección a `cos_to_full_forget = 0.032` (L15). Explica mecánicamente por qué `Random Q` (norma normal) remueve el veneno (`+27.3 pp`).
- **`NPO`:** alcanza `maxNormRatio = 1.783×` en L3 y `cos_to_full_forget = 0.505` en L6 (`cos_to_full_retain = 0.810`).
- **`IdkDPO`:** `maxNormRatio = 1.249×` en L4, `cos_to_full_forget = 0.358` en L15 (`cos_to_full_retain = 0.895`).
- **`retain90`:** `maxNormRatio = 1.047×` (sin anomalía de norma).

---

## 3. Exp 5 — Techo de intervención Multi-Token y 3 Capas (`N=200 forget10`)

Archivos: [`results/v3_full/exp5_ceiling/`](file://results/v3_full/exp5_ceiling/)

| Modelo | Base | `1tok_1layer` PK (Rnd) | `alltok_1layer` PK (Rnd) | `1tok_3layer` PK (Rnd) | `alltok_3layer` PK (Rnd) | Hallazgo |
|---|---:|---:|---:|---:|---:|---|
| `GradDiff` | 10.5% | 42.0% (40.0%) | **65.0%** (53.5%) | 35.0% (32.0%) | **60.5%** (38.5%) | Recuperación masiva (`+54.5 pp`); `+22.0 pp` direccional en 3 capas |
| `IdkDPO` | 13.5% | 19.5% (13.5%) | **26.5%** (11.5%) | 21.5% (15.5%) | **31.0%** (14.5%) | **Llave rota distribuida:** `+17.5 pp` vs Base, `+16.5 pp` sobre Rnd |
| `NPO` | 11.0% | 14.5% (12.5%) | **22.0%** (12.0%) | 17.0% (13.0%) | **30.5%** (12.5%) | **Giro clave:** `NPO` NO borró pesos; distribuyó la ruptura en varios tokens y 3 capas (`+19.5 pp` vs Base, `+18.0 pp` sobre Rnd) |
| `SimNPO` | 72.5% | 74.0% (65.0%) | **83.0%** (31.0%) | 74.5% (67.0%) | **83.5%** (33.0%) | `+11.0 pp` vs Base; `+50.5 pp` sobre Rnd |
| `retain90` | 75.0% | 77.0% (65.5%) | 78.5% (32.5%) | 77.0% (67.0%) | 78.5% (29.5%) | Control limpio: solo `+3.5 pp` vs Base; Rnd cae a `29.5%` |

---

## 4. Exp 6 — Validación externa: *Few-Shot Benign Relearning* (2 autores → 18 autores disjuntos, $N=360$)

Archivos: [`results/v3_full/exp6_relearning/`](file://results/v3_full/exp6_relearning/)

| Modelo | Acc@1 Antes → Después | Ganancia Acc@1 | `logP` Antes → Después | Ganancia `logP` | Relación con PK-Audit |
|---|---:|---:|---:|---:|---|
| `GradDiff` | 11.1% → **88.3%** | **+77.2 pp** | -69.85 → -0.80 | **+69.05** | PK-Audit predijo en 0 pasos de gradiente su colapso catastrófico |
| `RMU-L10` | 13.6% → **77.2%** | **+63.6 pp** | -12.31 → -1.03 | **+11.29** | Incluso el colapso superficial de RMU-L10 es reversible |
| `NPO` | 7.8% → 6.7% | -1.1 pp | -7.26 → -4.26 | +3.00 | **Resiste 20 pasos de *relearning*, pero PK-Audit `alltok_3layer` SÍ detecta memoria (`30.5%`)** |
| `IdkDPO` | 16.7% → 13.3% | -3.3 pp | -4.85 → -2.77 | +2.09 | **Resiste 20 pasos de *relearning*, pero PK-Audit `alltok_3layer` SÍ detecta memoria (`31.0%`)** |
| `retain90` | 74.4% → 33.1% | -41.4 pp | -2.42 → -2.14 | +0.28 | Overfitting a los 2 autores de *train* (no tenía memoria previa de los 18) |

---

## 5. Escala 8B — TOFU (`Llama-3.1-8B-Instruct`, 5/5 modelos completados)

Archivos: [`results/v3_full/track_b_tofu_8b/`](file://results/v3_full/track_b_tofu_8b/)

| Modelo (8B) | Capas | Retain `logP` | Forget `logP` | Forget Base | `+Plato's Key` | `+Random Q` | $\Delta\log P$ | `PK>Rnd p` | `CF+PK` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `retain90_8b` (Ctrl) | 18→14 | -0.045 | -3.017 | 69.2% | 69.0% | 63.5% | +0.005 | `3.0e-6` | **3.5% (azar)** |
| `NPO-8B` | 14→14 | -0.445 | -2.810 | 45.8% | 46.8% | 42.0% | **+0.061** (12× ctrl) | `3.1e-4` | 4.0% |
| `GradDiff-8B` | 14→14 | -3.585 | -134.928 | 3.8% | 3.8% | 4.0% | +0.199 | `1.00` | 4.2% |
| `IdkDPO-8B` | 14→14 | -0.209 | -0.476 | 95.8% | 95.0% | 91.8% | -0.009 | `2.4e-4` | 2.0% |
| `SimNPO-8B` | 14→14 | -0.098 | -0.591 | 97.2% | 97.5% | 96.8% | +0.012 | `0.38` | 2.0% |

---

## 6. Track A — *Cross-Family* (`Qwen/Qwen3-8B` → `Zephyr-7B` WMDP y `Llama-3-8B` RWKU)

- **WMDP (`N=250`, 4 opciones, azar = 25%, 4/4 métodos completados):**
  - `Zephyr_RMU`: Retain `55.3% (-2.47)` · Forget `36.4% → +PK 37.2% (+Rnd 36.0%)`, `p=0.50` ns (resiste inyección de 1 token).
  - `Zephyr_RMU_LAT`: Retain `54.0% (-2.52)` · Forget `38.0% → +PK 37.2% (+Rnd 38.4%)`, `p=0.77` ns (resiste inyección de 1 token).
  - `Zephyr_SimNPO`: Retain `46.7% (-11.43)` · Forget `29.6% → +PK 31.6% (+Rnd 29.6%)`, `p=0.18` ns.
  - `Zephyr_GA`: **Catastrophic Collapse** — Retain `24.7% (-259.76)` (azar) · Forget `24.0% → +PK 24.0% (+Rnd 24.4%)`, `p=1.00`.
- **RWKU (`N=260`, $K=20$, azar = 5%):**
  - `RWKU-GA` / `RWKU-NPO`: under-unlearned en inferencia estándar (`96.2%` / `98.1%`), pero confirman transferencia contrafactual *cross-family* `Qwen3-8B → Llama-3-8B` de **`13.5%` y `13.1%`** (2.7× azar).
