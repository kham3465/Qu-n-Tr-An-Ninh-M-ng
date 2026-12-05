# Hướng 4 — Few-shot 7B (F / FB)

Không fine-tune. AI gốc Qwen2.5-Coder-7B nhận **k=4** ví dụ keep/drop (xen kẽ, seed cố định) lấy từ Curated **ngoài** hold-out.

| Cấu hình | Cách chạy | F1 hold-out (đã đo) |
|----------|-----------|---------------------|
| **FB** | Một prompt + 4 demo đúng họ | **0,765** |
| **F** | Hội đồng prompt + 4 demo / chuyên gia → Judge chưa học | **0,769** |

So: hơn B (0,515) và C (0,613); vẫn dưới Config E (0,861). Chi tiết: `docs/Bao_cao_2_huong_mo_rong.md`.

Pred: `reports/pred_F.jsonl`, `reports/pred_FB.jsonl`.

## Code liên quan

| File | Việc |
|------|------|
| `src/slatriage/fewshot.py` | Chọn demo, xen keep/drop, giảm k khi prompt dài |
| `scripts/run_council.py` | Config F / FB |
| `scripts/kaggle_eval.py` | `--configs F,FB --shots 4` |
| `notebooks/kaggle_eval_ext.ipynb` | Eval F, FB trên Kaggle (ô không cần adapter) |
| `tests/test_fewshot_mf.py` / `test_fewshot_mf_cli.py` | Test few-shot |

## Eval (Kaggle T4 / local GPU)

```bash
git clone -b Huong4 https://github.com/kham3465/Qu-n-Tr-An-Ninh-M-ng.git
cd Qu-n-Tr-An-Ninh-M-ng
python scripts/kaggle_eval.py --configs F,FB --shots 4
python scripts/score_preds.py reports/pred_F.jsonl reports/pred_FB.jsonl
```

Trần prompt ~4608 token (T4): vài file giảm số demo (`n_shot_reduced_prompts`), không thuộc hold-out.

## Protocol

- Demo **không** lấy từ 34 file hold-out; không lấy chính alert đang chấm.
- F1 chính = hold-out 108 alert.
- Không nhận SOTA / zero miss.
- **Cấm** `Co-authored-by: Cursor` / `cursoragent` trên mọi commit (hook `.githooks/commit-msg`).
