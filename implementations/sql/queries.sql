-- Model Calibration, Quantization & Drift Queries (pytorch-lora-llm-finetuning-lab)
SELECT adapter_checkpoint, ece_score, quant_mae, psi_drift
FROM lora_adapter_checkpoints
WHERE promoted = 1
ORDER BY ece_score ASC;

SELECT promoted, COUNT(*) AS checkpoints, ROUND(AVG(psi_drift), 3) AS avg_psi
FROM lora_adapter_checkpoints
GROUP BY promoted;

SELECT COUNT(*) AS drifted_runs
FROM lora_adapter_checkpoints
WHERE psi_drift > 0.2;
