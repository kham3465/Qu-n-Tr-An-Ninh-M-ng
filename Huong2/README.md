# Hướng 2 — LoRA đa họ (role M · cấu hình H / Hd)

Một adapter QLoRA học chung ba họ R/A/C (điều kiện họ qua system prompt), thay vì ba adapter chuyên gia riêng.

| Cấu hình | Chuyên gia | Judge | So với |
|----------|------------|-------|--------|
| **Hd** | LoRA M (đa họ) | chưa học (prompt) | Config D |
| **H** | LoRA M (đa họ) | LoRA J đã học | Config E |

**F1 hold-out (đã đo):** Hd ≈ **0,754** (≈ D 0,757); H ≈ **0,515** (Judge cũ không chuyển được sang M).

Chi tiết số: `docs/Bao_cao_2_huong_mo_rong.md` · pred: `reports/pred_H.jsonl`, `reports/pred_Hd.jsonl`.

## Code liên quan

| File | Việc |
|------|------|
| `scripts/train_lora.py` | `--roles M` · `--mf-cap` · dựng `sft_M` từ R+A+C |
| `scripts/kaggle_train.py` | Train trên Kaggle |
| `scripts/kaggle_eval.py` | `--configs H,Hd` |
| `notebooks/kaggle_train_mf.ipynb` | Notebook train M trên T4 |
| `src/slatriage/prompts.py` / `agents.py` | Prompt đa họ + load adapter M |
| `tests/test_fewshot_mf*.py` | Test CLI M / H / Hd |

## Train (Kaggle T4)

```bash
# Trong repo (nhánh Huong2)
python scripts/train_lora.py --roles M --out-dir work/adapters
# hoặc notebook:
# notebooks/kaggle_train_mf.ipynb
```

`sft_M` = gộp `data/sft/combined/sft_{R,A,C}.jsonl` (đã loại hold-out), shuffle, optional `--mf-cap` mỗi họ.

## Eval

```bash
python scripts/kaggle_eval.py --configs H,Hd
python scripts/score_preds.py reports/pred_H.jsonl reports/pred_Hd.jsonl
```

## Protocol

- Hold-out 34 file cấm học (giống E/D).
- F1 chính = hold-out 108 alert; full-set chỉ tham khảo.
- Không nhận SOTA / zero miss.
- Adapter `.safetensors` không commit — để Drive / Kaggle dataset.
