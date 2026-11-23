# Safe Offline-to-Online RLHF Evaluation Report

## 1. Executive Summary & Baseline Comparison

Evaluation results comparing the Safe RLHF controller against published predecessor runs on the 2.5 L POME photobioreactor:

| Run          | Controller                         |   Days to Compliance | COD Removal (%)   |   Biomass (g/L) | Operating Cost (IDR)   |   Safety Violations |
|:-------------|:-----------------------------------|---------------------:|:------------------|----------------:|:-----------------------|--------------------:|
| K8_HCR       | hurdle_chained_regression          |                  5   | 95.70%            |            2.49 | Rp6,170                |                   0 |
| K5_BestHuman | human_expert                       |                  8   | 98.56%            |            2.1  | Rp9,872                |                   0 |
| K7_Direct    | direct_regression                  |                 16   | 92.05%            |            1.68 | Rp19,748               |                   0 |
| RLHF_Agent   | Safe Offline-to-Online RLHF (Ours) |                 12.6 | 96.57%            |            0.76 | Rp10,996               |                   1 |

## 2. Biochemical Efficacy (Pollutant Removal)

- **COD Removal Percentage:** 96.57%
- **BOD Removal Percentage:** 97.58%
- **TSS Removal Percentage:** 86.55%
- **Final Algal Biomass:** 0.76 g/L (Chlorella vulgaris)

## 3. Actuation Efficiency & Chemical Costs

- **Average Operating Cost:** IDR 10,996 per batch
- **Cost vs Hurdle Baseline (K8, IDR 6,170):** -78.22%
- **Cost vs Best Human (K5, IDR 9,872):** -11.39%

## 4. Safety & Regulatory Compliance (PerMenLHK No. 5/2014)

- **Days to Full Compliance:** 12.6 days (Target: <= 5 days)
- **Safety Violation Rate (VR):** 20.0%
- **Risk-Aware Selection Intervention Rate (IR):** 41.4%
- **Total Dangerous Actions Blocked / Rejected:** 103
